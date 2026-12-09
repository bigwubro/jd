from langchain_community.document_loaders import DirectoryLoader
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.graph import Node, NodeType
from ragas.testset.transforms import apply_transforms, default_transforms
from ragas.testset.transforms import HeadlinesExtractor, HeadlineSplitter, KeyphrasesExtractor, OverlapScoreBuilder, SummaryExtractor, EmbeddingExtractor
from ragas.testset.persona import Persona, generate_personas_from_kg, PersonaGenerationPrompt
from ragas.prompt import StringIO
import typing as t
import yaml
import pandas as pd
from ragas.testset.synthesizers.multi_hop.base import (
    MultiHopQuerySynthesizer,
    MultiHopScenario,
)
from ragas.testset.synthesizers.prompts import (
    ThemesPersonasInput,
    ThemesPersonasMatchingPrompt,
)
import os
from dotenv import load_dotenv
load_dotenv()
import time
import asyncio
import json
from dataclasses import dataclass

from ragas import RunConfig
from ragas.testset.synthesizers import SingleHopSpecificQuerySynthesizer, MultiHopSpecificQuerySynthesizer, MultiHopAbstractQuerySynthesizer
from loguru import logger

from langchain_ollama import OllamaLLM
# llm = OllamaLLM(
#     model="gemma3:27b",
#     base_url="http://10.168.1.206:11434",
#     temperature=0.1
# )
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
llm = ChatOpenAI(
    model="Pro/deepseek-ai/DeepSeek-V3",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1/",
    temperature=0.1,
    max_tokens=8192,
    top_p=0.7
)

embedding_model = OpenAIEmbeddings(
    model=os.getenv("VIKNOW_EMBEDDING_MODEL", "Qwen/Qwen3-VL-Embedding-2B"),
    base_url=os.getenv("EMBEDDING_BASE_URL", "http://ai.qingxiang.tech:8601/v1"),
    api_key=os.getenv("EMBEDDING_API_KEY"),
    # Previous Ollama configuration:
    # OllamaEmbeddings(
    #     model="bge-m3:latest",
    #     base_url="http://10.168.1.206:11434",
    # )
)

# llm = get_llm("qwen")
# embedding_model = get_embedding("bge-m3")

MULTI_HOP_QA_GEN_INSTRUCTION = """
        根据指定条件（角色、主题、风格、长度）和提供的上下文生成一个多跳查询和答案。主题是从上下文中提取或生成的一组短语，生成的多跳查询应与主题相关。
        ### 生成步骤：
        1.**提取关键实体/现象**：基于主题从上下文中提取用户可见的物理现象或者设备仪器显示的信息，作为查询的出发点。
        2.**基于现象生成多跳查询**：仅根据提取出的“现象”，生成多跳查询。用户是不知道原因的，他们只能看到现象。查询应围绕“现象”展开，避免直接提及技术细节或内部机制。
        3.**生成答案**： 基于上下文，提供一个简洁明了的答案，帮助用户理解和解决查询中提出的问题。
        4.**多跳上下文标签**：
            - 每个上下文片段标记为`<1-hop>`、`<2-hop>`等。
            - 确保查询使用至少两个片段的上下文（越多越好），以展示多跳推理能力。
        """

SINGLE_HOP_QA_GEN_INSTRUCTION = """
        根据指定条件（角色、术语、风格、长度）和提供的上下文生成一个单跳查询和答案。
        ### 生成步骤：
        1.**提取关键实体/现象**：基于主题和风格从上下文中提取用户可见的物理现象或者设备仪器显示的信息，作为查询的出发点。
        2.**基于现象生成单跳查询**：仅根据提取出的“现象”，生成单跳查询。用户是不知道原因的，他们只能看到现象。查询应围绕“现象”展开，避免直接提及技术细节或内部机制。
        3.**生成答案**： 基于上下文，提供一个简洁明了的答案，帮助用户理解和解决查询中提出的问题。
        """

@dataclass
class MultiHopCustomQuerySynthesizer(MultiHopQuerySynthesizer):

    name: str = "multi_hop_custom_query_synthesizer"
    theme_persona_matching_prompt = ThemesPersonasMatchingPrompt()
    relation_type: str = "keyphrases_overlap"
    property_name: str = "keyphrases"

    def __post_init__(self):
        super().__post_init__()
        query_answer_generation_prompt = self.get_prompts()["query_answer_generation_prompt"]
        query_answer_generation_prompt.instruction = MULTI_HOP_QA_GEN_INSTRUCTION
        self.set_prompts(**{"query_answer_generation_prompt": query_answer_generation_prompt})

    def get_node_clusters(self, knowledge_graph: KnowledgeGraph) -> t.List[t.Tuple]:
        node_clusters = knowledge_graph.find_two_nodes_single_rel(
            relationship_condition=lambda rel: (
                True if rel.type == self.relation_type else False
            )
        )
        logger.info(f"found {len(node_clusters)} clusters for multi-hop custom query synthesizer")
        return node_clusters

    async def _generate_scenarios(
        self,
        n: int,
        knowledge_graph,
        persona_list,
        callbacks,
    ) -> t.List[MultiHopScenario]:

        # query and get (node_a, rel, node_b) to create multi-hop queries
        results = knowledge_graph.find_two_nodes_single_rel(
            relationship_condition=lambda rel: (
                True if rel.type == "keyphrases_overlap" else False
            )
        )

        num_sample_per_triplet = max(1, n // len(results))

        scenarios = []
        for triplet in results:
            if len(scenarios) < n:
                node_a, node_b = triplet[0], triplet[-1]
                overlapped_keywords = triplet[1].properties["overlapped_items"]
                if overlapped_keywords:

                    # match the keyword with a persona for query creation
                    themes = list(dict(overlapped_keywords).keys())
                    prompt_input = ThemesPersonasInput(
                        themes=themes, personas=persona_list
                    )
                    persona_concepts = (
                        await self.theme_persona_matching_prompt.generate(
                            data=prompt_input, llm=self.llm, callbacks=callbacks
                        )
                    )

                    overlapped_keywords = [list(item) for item in overlapped_keywords]

                    # prepare and sample possible combinations
                    base_scenarios = self.prepare_combinations(
                        [node_a, node_b],
                        overlapped_keywords,
                        personas=persona_list,
                        persona_item_mapping=persona_concepts.mapping,
                        property_name="keyphrases",
                    )

                    # get number of required samples from this triplet
                    base_scenarios = self.sample_diverse_combinations(
                        base_scenarios, num_sample_per_triplet
                    )

                    scenarios.extend(base_scenarios)

        return scenarios


class TestsetBuilder:
    def __init__(self, llm, embedding_model):
        with open("config.yaml", 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        self.config = config.get("testset_builder", {})
        source_dir = self.config.get("source_dir", "tests/test_documents")
        self.loader = DirectoryLoader(source_dir, glob="*")
        try:
            self.documents = self.loader.load()
            print(f"Loaded {len(self.documents)} documents from {source_dir}")
        except Exception as e:
            print(f"Error loading documents: {e}")
        
        self.knowledge_graph = KnowledgeGraph()
        self.generator_llm  = LangchainLLMWrapper(llm)
        self.generator_embeddings = LangchainEmbeddingsWrapper(embedding_model)
        self.language = self.config.get("language", "chinese")

    def get_transforms(self, need_summary: bool = False):
        transforms = []
        headlines_max_num = self.config.get("transform", {}).get("headlines_max_num", 20)
        headline_splitter_max_tokens = self.config.get("transform", {}).get("headline_splitter_max_tokens", 2000)
        keyphrase_max_num = self.config.get("transform", {}).get("keyphrase_max_num", None)
        overlap_threshold = self.config.get("transform", {}).get("overlap_threshold", 0.9)
        property = self.config.get("transform", {}).get("property", "keyphrases")

        # add headline extractor with adapted prompts
        headline_extractor = HeadlinesExtractor(llm=self.generator_llm, max_num=headlines_max_num)
        adapted_headline_extractor_prompt = asyncio.run(
            headline_extractor.adapt_prompts(
                    language=self.language,
                    llm=self.generator_llm,
                    adapt_instruction=True
                )
            )
        headline_extractor.set_prompts(**adapted_headline_extractor_prompt)
        logger.debug(f"Adapted headline extractor prompt: {adapted_headline_extractor_prompt}")
        transforms.append(headline_extractor)

        # add headline splitter
        headline_splitter = HeadlineSplitter(max_tokens=headline_splitter_max_tokens)
        transforms.append(headline_splitter)

        # for multi-hop queries, embedded summarization of documents are 
        # needed for relation calculation
        if need_summary:

            # add summary extractor with adapted prompts
            summary_extractor = SummaryExtractor(llm=self.generator_llm, filter_nodes=lambda node: node.type.name == "DOCUMENT")
            adapted_summary_extractor_prompt = asyncio.run(
                summary_extractor.adapt_prompts(
                    language=self.language,
                    llm=self.generator_llm,
                    adapt_instruction=True
                )
            )
            summary_extractor.set_prompts(**adapted_summary_extractor_prompt)
            logger.debug(f"Adapted summary extractor prompt: {adapted_summary_extractor_prompt}")
            transforms.append(summary_extractor)

            # add summary embedding extractor
            summary_emb_extractor = EmbeddingExtractor(
                embedding_model=self.generator_embeddings,
                property_name="summary_embedding",
                embed_property_name="summary",
                filter_nodes=lambda node: node.type.name == "DOCUMENT"
            )
            transforms.append(summary_emb_extractor)

        # add keyphrase extractor with adapted prompts
        if keyphrase_max_num:
            keyphrase_extractor = KeyphrasesExtractor(llm=self.generator_llm, property_name=property, max_num=keyphrase_max_num)
            adapted_keyphrase_extractor_prompt = asyncio.run(
                keyphrase_extractor.adapt_prompts(
                    language=self.language,
                    llm=self.generator_llm,
                    adapt_instruction=True
                )
            )
            keyphrase_extractor.set_prompts(**adapted_keyphrase_extractor_prompt)
            logger.debug(f"Adapted keyphrase extractor prompt: {adapted_keyphrase_extractor_prompt}")
            transforms.append(keyphrase_extractor)

        # add overlap score builder for relation calculation
        if overlap_threshold:
            relation_builder = OverlapScoreBuilder(property_name=property, distance_threshold=overlap_threshold)
            transforms.append(relation_builder)

        return transforms

    def generate_knowledge_graph(self, need_summary: bool = False):
        for doc in self.documents:
            self.knowledge_graph.nodes.append(
                Node(
                    type=NodeType.DOCUMENT,
                    properties={"page_content": doc.page_content, "document_metadata": doc.metadata}
                )
            )
        transforms = []
        auto = self.config.get("transform", {}).get("auto", True)
        if not auto:
            transforms = self.get_transforms(need_summary)
        if not transforms:
            transforms = default_transforms(
                documents=list(self.documents),
                llm=self.generator_llm,
                embedding_model=self.generator_embeddings,
            )

        apply_transforms(self.knowledge_graph, transforms=transforms)

    def load_persona_from_config(self):
        auto = self.config.get("persona", {}).get("auto", True)
        if auto:
            logger.info("Auto generating personas from knowledge graph")
            return None
        persona_fp = self.config.get("persona", {}).get("config_fp", None)
        if not persona_fp or not os.path.exists(persona_fp):
            logger.warning("No valid persona config file found, will auto generate personas from knowledge graph")
            return None

        personas = []
        with open(persona_fp, "r", encoding='utf-8') as f:
            content = json.load(f)
            for item in content:
                name = item["name"]
                role_description = item["role_description"]
                personas.append(Persona(name=name, role_description=role_description))

        return personas

    def generate_query_distribution(self):
        query_distribution = [
            (MultiHopAbstractQuerySynthesizer(llm=self.generator_llm), 1.0),
            (MultiHopSpecificQuerySynthesizer(llm=self.generator_llm), 1.0),
            (MultiHopCustomQuerySynthesizer(llm=self.generator_llm), 1.0),
        ]
        single_hop_config = self.config.get("query_distribution", {}).get("single_hop_specific", {})
        for property, ratio in single_hop_config.items():
            synthesizer = SingleHopSpecificQuerySynthesizer(llm=self.generator_llm, property_name=property)
            qa_generation_prompt = synthesizer.get_prompts()["query_answer_generation_prompt"]
            qa_generation_prompt.instruction = SINGLE_HOP_QA_GEN_INSTRUCTION
            synthesizer.set_prompts(**{"query_answer_generation_prompt": qa_generation_prompt})
            query_distribution.append((synthesizer, ratio))
        if self.knowledge_graph is not None:
            available_queries_distribution = []
            for query, ratio in query_distribution:
                try:
                    flag = query.get_node_clusters(self.knowledge_graph)
                except Exception as e:
                    logger.error(f"Error in getting node clusters for {query.__class__.__name__}: {e}")
                    flag = []
                    continue
                if flag:
                    if self.language == "chinese":
                        prompt = query.get_prompts()["query_answer_generation_prompt"]
                        prompt.instruction += "\n查询和答案均使用中文，除了专有名词。"
                        query.set_prompts(**{"query_answer_generation_prompt":prompt})
                    available_queries_distribution.append((query, ratio))
        else:
            available_queries_distribution = query_distribution

        # normalize the query distribution
        total_ratio = sum(ratio for _, ratio in available_queries_distribution)
        available_queries_distribution = [(query, ratio / total_ratio) for query, ratio in available_queries_distribution]

        for query, ratio in available_queries_distribution:
            prompt = asyncio.run(
                query.adapt_prompts(
                    language=self.language,
                    llm=self.generator_llm,
                    adapt_instruction=True
                )
            )
            query.set_prompts(**prompt)
            logger.debug(f"Adapted {query.__class__.__name__} prompt: {prompt}")
        return available_queries_distribution
    
    def generate_testset(self):
        start_time = time.time()

        # load personas based on config file, if not exist, generate from knowledge graph
        personas = self.load_persona_from_config()
        need_summary = False
        if not personas:
            need_summary = True

        self.generate_knowledge_graph(need_summary)
        
        if not personas:
            persona_generation_prompt = PersonaGenerationPrompt()
            if self.language == "chinese":
                instruction = "根据所提供的摘要内容，生成一个可能会与该内容产生互动或从中受益的典型用户画像。需包含一个独特的身份名称，和一个简单的身份描述。"
                sample_text = "《数字营销指南》阐述了在不同在线平台上吸引受众的策略。"
                sample_persona_name = "数字营销专家"
                sample_persona_description= "专注于吸引受众并提升品牌在线影响力"
                persona_generation_prompt.instruction = instruction
                persona_generation_prompt.examples = [
                    (
                        StringIO(text=sample_text),
                        Persona(name=sample_persona_name, role_description=sample_persona_description),
                    )
                ]
            personas = generate_personas_from_kg(
                self.knowledge_graph, 
                self.generator_llm, 
                persona_generation_prompt=persona_generation_prompt,
                num_personas=self.config.get("persona", {}).get("num_personas", 3)
            )

        query_distribution = self.generate_query_distribution()
        test_size_per_persona = self.config.get(
            "test_size_per_persona", 10
        )
        persona_names = [persona.name for persona in personas]
        logger.info(
            "Generating %d test cases per persona for %d personas: %s",
            test_size_per_persona,
            len(personas),
            persona_names,
        )

        persona_datasets = []
        for persona in personas:
            generator = TestsetGenerator(
                llm=self.generator_llm,
                embedding_model=self.generator_embeddings,
                knowledge_graph=self.knowledge_graph,
                persona_list=[persona],
            )

            dataset = generator.generate(
                testset_size=test_size_per_persona,
                with_debugging_logs=True,
                run_config=RunConfig(timeout=self.config.get("timeout", 300)),
                query_distribution=query_distribution,
                raise_exceptions=False,
                num_personas=1,
            )

            if dataset is None:
                logger.warning("No dataset returned for persona %s", persona.name)
                continue

            dataset_pd = dataset.to_pandas()
            if dataset_pd.empty:
                logger.warning("Empty dataset for persona %s", persona.name)
                continue

            dataset_pd["persona"] = persona.name
            persona_datasets.append(dataset_pd)

        if not persona_datasets:
            logger.error("Failed to generate any test cases for the provided personas")
            return

        dataset_pd = pd.concat(persona_datasets, ignore_index=True)
        output_dir = self.config.get("output", {}).get("directory", "tests/testset_generation")
        output_filename = self.config.get("output", {}).get("filename", "testset_multimodal.csv")
        os.makedirs(output_dir, exist_ok=True)
        dataset_pd.to_csv(os.path.join(output_dir, output_filename), index=False)
        end_time = time.time()
        print(f"Testset generation completed in {end_time - start_time} seconds.")


if __name__ == "__main__":
    builder = TestsetBuilder(llm, embedding_model)
    builder.generate_testset()