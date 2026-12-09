import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "answer_with_context_RAG_v2.py"
SPEC = importlib.util.spec_from_file_location("answer_with_context_RAG_v2", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ExtractApiAnswerTests(unittest.TestCase):
    def test_extracts_v2_top_level_response_when_answer_is_null(self):
        response = {
            "answer": None,
            "response": "2.0 的模型回答",
            "context": ["context-a"],
            "metadata": {"tool_calls": []},
            "langfuse_trace_id": "238f069d789deeaa7e230d7bb2d488bf",
        }

        content, contexts, metadata, performance = MODULE._extract_api_answer(response)

        self.assertEqual(content, "2.0 的模型回答")
        self.assertEqual(contexts, ["context-a"])
        self.assertEqual(
            metadata,
            {
                "tool_calls": [],
                "langfuse_trace_id": "238f069d789deeaa7e230d7bb2d488bf",
            },
        )
        self.assertEqual(performance, {})

    def test_extracts_v2_response_object(self):
        response = {
            "response": {
                "content": "对象形式的回答",
                "retrieved_contexts": ["context-b"],
                "metadata": {"citations": {"1": "source"}},
                "performance": {"token_out": 12},
            }
        }

        content, contexts, metadata, performance = MODULE._extract_api_answer(response)

        self.assertEqual(content, "对象形式的回答")
        self.assertEqual(contexts, ["context-b"])
        self.assertEqual(metadata, {"citations": {"1": "source"}})
        self.assertEqual(performance, {"token_out": 12})

    def test_remains_compatible_with_v1_envelope(self):
        response = {
            "body": {
                "answer": {
                    "content": "1.0 的模型回答",
                    "retrieved_contexts": ["context-c"],
                    "metadata": {"source": "legacy"},
                }
            }
        }

        content, contexts, metadata, _ = MODULE._extract_api_answer(response)

        self.assertEqual(content, "1.0 的模型回答")
        self.assertEqual(contexts, ["context-c"])
        self.assertEqual(metadata, {"source": "legacy"})

    def test_json_null_never_becomes_literal_none(self):
        content, contexts, metadata, performance = MODULE._extract_api_answer(
            {"answer": None, "response": None}
        )

        self.assertEqual(content, "")
        self.assertNotEqual(content, "None")
        self.assertEqual(contexts, [])
        self.assertEqual(metadata, {})
        self.assertEqual(performance, {})

    def _platform_client(self, events, run_status="completed", output=""):
        started = Mock()
        started.raise_for_status.return_value = None
        started.json.return_value = {"run_id": "run-1", "session_id": "session-1"}
        run = Mock()
        run.raise_for_status.return_value = None
        run.json.return_value = {"id": "run-1", "status": run_status, "output": output}
        history = Mock()
        history.raise_for_status.return_value = None
        history.json.return_value = events
        client = Mock()
        client.post.return_value = started
        client.get.side_effect = [run, history]
        return client

    def test_api_null_answer_is_rejected_instead_of_written_to_csv(self):
        client = self._platform_client(
            [
                {
                    "type": "message_completed",
                    "payload": {"text": "", "citations": {}, "token_usage": {}},
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "returned no model answer.*tool_call_count=0"):
            MODULE._call_answer_with_context_sync(
                client=client,
                api_url="http://example.invalid",
                access_token="token",
                agent_model="siliconflow:zai-org/GLM-5.2",
                trace_name="AutoTest-2.0-test",
                knowledgebase_id="",
                question="question",
                style="detailed",
                cid="cid",
                did="did",
                rid="rid",
                attachment=[],
                timeout_s=1,
                retries=0,
                request_label="test",
            )
        self.assertEqual(
            client.post.call_args.kwargs["json"]["agent_model"],
            "siliconflow:zai-org/GLM-5.2",
        )
        self.assertEqual(client.post.call_args.kwargs["headers"]["X-App-Key"], "token")

    def test_library_ids_preserve_multiple_platform_libraries(self):
        for library_ids, expected in (
            (None, [MODULE.DEFAULT_LIBRARY_ID]),
            (["library-1"], ["library-1"]),
            (["library-1", "library-2"], ["library-1", "library-2"]),
        ):
            with self.subTest(library_ids=library_ids):
                client = self._platform_client(
                    [
                        {
                            "type": "message_completed",
                            "payload": {"text": "回答", "citations": {}, "token_usage": {}},
                        }
                    ],
                    output="回答",
                )
                MODULE._call_answer_with_context_sync(
                    client=client,
                    api_url="http://example.invalid/api/v1/eval/runs",
                    access_token="token",
                    agent_model="默认模型",
                    trace_name="trace",
                    knowledgebase_id="",
                    question="question",
                    style="detailed",
                    cid="cid",
                    did="did",
                    rid="rid",
                    attachment=[],
                    timeout_s=1,
                    retries=0,
                    request_label="test",
                    library_ids=library_ids,
                )
                payload = client.post.call_args.kwargs["json"]
                self.assertEqual(payload["library_ids"], expected)
                self.assertNotIn("agent_model", payload)
                self.assertTrue(
                    client.post.call_args.args[0].endswith(
                        "/api/v1/agent/agents/viknow-v2/sessions"
                    )
                )

    def test_platform_events_fill_search_summaries_and_context(self):
        answer, context, metadata, performance = MODULE._result_from_platform_events(
            [
                {"type": "run_started", "created_at": "2026-11-09T12:00:00+00:00"},
                {"type": "model_call_started", "payload": {}},
                {
                    "type": "message_delta",
                    "created_at": "2026-11-09T12:00:02+00:00",
                    "payload": {"text": "片"},
                },
                {
                    "type": "tool_call_completed",
                    "payload": {
                        "id": "call-1",
                        "name": "knowledge_search",
                        "arguments": {"query": "盘车"},
                        "result": json.dumps(
                            {
                                "data": {
                                    "library_id": "Regression_Test_Lib",
                                    "query": "盘车",
                                    "evidence": [
                                        {
                                            "id": "chunk-1",
                                            "title": "救援.mp4",
                                            "metadata": {
                                                "asset_id": "asset-1",
                                                "library_id": "Regression_Test_Lib",
                                                "chunk_id": "chunk-1",
                                                "begin_ts": 180,
                                                "end_ts": 210,
                                            },
                                        }
                                    ],
                                }
                            }
                        ),
                    },
                },
                {
                    "type": "message_completed",
                    "payload": {
                        "text": "装在轴心上",
                        "citations": {},
                        "token_usage": {"input_tokens": 10, "output_tokens": 4},
                    },
                },
            ],
            {"id": "run-1", "status": "completed"},
            trace_name="AutoTest-2.0-test",
        )
        self.assertEqual(answer, "装在轴心上")
        self.assertEqual(context[1]["name"], "knowledge_search")
        self.assertEqual(metadata["search_result_summaries"][0]["candidates"][0]["asset_id"], "asset-1")
        self.assertEqual(
            metadata["search_result_summaries"][0]["candidates"][0]["time_range"],
            {"start_seconds": 180, "end_seconds": 210},
        )
        knowledge_record = next(
            record
            for record in metadata["tool_call_records"]
            if record["name"] == "knowledge_search"
        )
        self.assertEqual(
            knowledge_record["evidence"][0]["time_range"],
            {"start_seconds": 180, "end_seconds": 210},
        )
        self.assertEqual(knowledge_record["evidence"][0]["asset_id"], "asset-1")
        self.assertEqual(metadata["trace_id"], "run-1")
        self.assertEqual(performance["token_in"], 10)
        self.assertEqual(performance["token_out"], 4)
        self.assertEqual(performance["tool_call_count"], 1)
        self.assertEqual(performance["thinking_step"], 1)
        self.assertEqual(performance["ttft"], 2.0)

    def test_search_summary_preserves_all_document_parts(self):
        _, _, metadata, _ = MODULE._result_from_platform_events(
            [{
                "type": "tool_call_completed",
                "payload": {
                    "name": "knowledge_search",
                    "result": json.dumps({
                        "data": {
                            "library_id": "docs",
                            "evidence": [{
                                "id": "chunk-1",
                                "metadata": {"full_doc_id": "manual.pdf"},
                                "parts": [
                                    {"page": 3, "bbox": [1, 2, 30, 40], "page_size": [100, 200]},
                                    {"page": 4, "bbox": [2, 3, 35, 45], "page_size": [100, 200]},
                                ],
                            }],
                        },
                    }),
                },
            }],
            {"id": "run-1", "status": "completed"},
            trace_name="trace",
        )

        candidate = metadata["search_result_summaries"][0]["candidates"][0]
        evidence = metadata["tool_call_records"][0]["evidence"][0]
        self.assertEqual(len(candidate["segments"]), 2)
        self.assertEqual(len(evidence["segments"]), 2)

    def test_platform_events_add_document_text_to_citations(self):
        answer, _, metadata, _ = MODULE._result_from_platform_events(
            [
                {
                    "type": "tool_call_completed",
                    "payload": {
                        "name": "knowledge_search",
                        "result": json.dumps({
                            "data": {
                                "library_id": "docs",
                                "evidence": [{
                                    "id": "chunk-1",
                                    "metadata": {"full_doc_id": "manual.pdf", "page": 3},
                                    "content": "文档原文证据",
                                }],
                            }
                        }),
                    },
                },
                {
                    "type": "message_completed",
                    "payload": {
                        "text": "答案[1]",
                        "citations": {
                            "1": {
                                "type": "text",
                                "marker": "[1]",
                                "source": {"evidence_id": "chunk-1"},
                            }
                        },
                    },
                },
            ],
            {"id": "run-1", "status": "completed"},
            trace_name="trace",
        )
        self.assertEqual(answer, "答案[1]")
        self.assertEqual(
            metadata["citations"]["1"]["source"]["segment_content"],
            "文档原文证据",
        )
        self.assertEqual(metadata["citations"]["1"]["source"]["page"], 3)


class DirectBatchTests(unittest.TestCase):
    def test_run_one_round_writes_langfuse_trace_id_to_trace_id_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_csv = Path(temp_dir) / "questions.csv"
            pd.DataFrame([{"user_input": "问题", "reference": "答案"}]).to_csv(
                input_csv, index=False, encoding="utf-8-sig"
            )
            trace_id = "238f069d789deeaa7e230d7bb2d488bf"
            with patch.object(
                MODULE,
                "execute_queries_indexed_http_sync",
                return_value={0: ("回答", [], {"langfuse_trace_id": trace_id}, {})},
            ):
                generated = MODULE.run_one_round(
                    combos=[MODULE.TestCombo(qa_csv_basename=input_csv.name)],
                    qa_basename_to_path={input_csv.name: str(input_csv)},
                    round_idx=1,
                    api_url="http://example.invalid/api/v1/eval/runs",
                    access_token="token",
                    agent_model="model",
                    trace_name="AutoTest-2.0-test",
                    style="detailed",
                    max_workers=1,
                    timeout_s=1,
                    retries=0,
                )

            self.assertEqual(generated[0].loc[0, "trace_id"], trace_id)

    def test_direct_batch_uses_pipeline_values_and_writes_each_round(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_csv = temp_path / "questions.csv"
            pd.DataFrame([{"user_input": "问题", "reference": "答案"}]).to_csv(
                input_csv, index=False, encoding="utf-8-sig"
            )
            generated = pd.DataFrame(
                [
                    {
                        "user_input": "问题",
                        "response": "回答",
                        "retrieved_contexts": "[]",
                    }
                ]
            )

            with patch.object(
                MODULE,
                "run_one_round",
                return_value=[generated],
            ) as run_one_round:
                result = MODULE.main_direct_batch(
                    input_csvs=[str(input_csv)],
                    query_type="复杂问题",
                    rounds=2,
                    api_url="http://example.invalid/api/v1/eval/runs",
                    access_token="token",
                    agent_model="model",
                    trace_name="AutoTest-2.0-test",
                    max_workers=1,
                    style="detailed",
                    output_dir=str(temp_path),
                    date_str="20260807",
                    timeout_s=1,
                    retries=0,
                )

            self.assertEqual(result, 0)
            self.assertEqual(run_one_round.call_count, 2)
            self.assertEqual(
                run_one_round.call_args.kwargs["trace_name"],
                "AutoTest-2.0-test",
            )
            for round_idx in (1, 2):
                output_csv = temp_path / f"复杂问题_20260807_{round_idx}.csv"
                self.assertTrue(output_csv.is_file())
                self.assertNotIn(
                    "retrieved_contexts",
                    pd.read_csv(output_csv).columns,
                )


class EvalRunsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts" / "answer_with_context_RAG_v2.0api.py"
        spec = importlib.util.spec_from_file_location("answer_with_context_eval_runs", path)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    def test_context_trace_and_retrieved_passages_are_separate(self):
        trace = [{"role": "tool", "name": "knowledge_search", "content": "{}"}]
        answer, contexts, metadata, _ = self.module._extract_api_answer({
            "response": "answer", "context": trace, "retrieved_contexts": ["passage"]
        })
        self.assertEqual(answer, "answer")
        self.assertEqual(contexts, ["passage"])
        self.assertEqual(metadata["context_trace_raw"], trace)
        self.assertEqual(self.module._extract_api_answer({"response": "answer", "context": trace})[1], [])

    def test_request_sends_configured_user_id(self):
        response = Mock()
        response.json.return_value = {"response": "answer"}
        client = Mock()
        client.post.return_value = response
        self.module._call_answer_with_context_sync(
            client=client, api_url="http://example.invalid", access_token="token",
            agent_model="model", trace_name="trace", knowledgebase_id="", question="q",
            style="detailed", cid="", did="", rid="", attachment=[], timeout_s=1,
            retries=0, request_label="test", user_id="configured-user",
        )
        self.assertEqual(client.post.call_args.kwargs["json"]["user_id"], "configured-user")
        self.assertEqual(client.post.call_args.kwargs["headers"], {"access-token": "token"})

    def test_round_keeps_retrieval_and_trace_and_preserves_input_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_csv = Path(temp_dir) / "questions.csv"
            pd.DataFrame([{"问题内容": "问题", "标答": "答案", "did": "00123"}]).to_csv(input_csv, index=False)
            trace = [{"role": "tool", "name": "knowledge_search", "content": "{}"}]
            with patch.object(self.module, "execute_queries_indexed_http_sync", return_value={
                0: ("回答", ["证据"], {"context_trace_raw": trace}, {})
            }):
                frame = self.module.run_one_round(
                    combos=[self.module.TestCombo(input_csv.name)], qa_basename_to_path={input_csv.name: str(input_csv)},
                    round_idx=1, api_url="http://example.invalid", access_token="token", agent_model="model",
                    trace_name="trace", style="detailed", max_workers=1, timeout_s=1, retries=0,
                    user_id="configured-user",
                )[0]
            self.assertEqual(frame.at[0, "did"], "00123")
            self.assertEqual(frame.at[0, "reference"], "答案")
            self.assertEqual(json.loads(frame.at[0, "context"]), trace)
            self.assertEqual(json.loads(frame.at[0, "retrieved_contexts"]), ["证据"])
            self.assertEqual(frame.at[0, "agent_evidence_context_status"], "unscored_no_agent_evidence")

    def test_batch_returns_failure_when_every_request_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_csv = Path(temp_dir) / "questions.csv"
            pd.DataFrame([{"user_input": "question"}]).to_csv(input_csv, index=False)
            with patch.object(self.module, "run_one_round", return_value=[pd.DataFrame([
                {"user_input": "question", "response": "", "request_status": "request_error"}
            ])]):
                result = self.module.main_direct_batch(
                    input_csvs=[str(input_csv)], query_type="test", rounds=1,
                    api_url="http://example.invalid", access_token="token", agent_model="model",
                    trace_name="trace", max_workers=1, style="detailed", output_dir=temp_dir,
                    date_str="20260101", timeout_s=1, retries=0,
                )
            self.assertEqual(result, 1)
            self.assertTrue((Path(temp_dir) / "test_20260101_1.csv").is_file())

    def test_checkpoint_invalidated_when_user_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_csv = Path(temp_dir) / "questions.csv"
            pd.DataFrame([{"user_input": "question"}]).to_csv(input_csv, index=False)

            def execute(**kwargs):
                result = ("answer", [], {self.module.AUTOTEST_STATUS_KEY: "success"}, {})
                kwargs["on_result"](0, result)
                return {0: result}

            with patch.object(self.module, "execute_queries_indexed_http_sync", side_effect=execute) as mock_execute:
                for user_id in ("user-a", "user-a", "user-b"):
                    self.module.run_one_round(
                        combos=[self.module.TestCombo(input_csv.name)], qa_basename_to_path={input_csv.name: str(input_csv)},
                        round_idx=1, api_url="http://example.invalid", access_token="token", agent_model="model",
                        trace_name="trace", style="detailed", max_workers=1, timeout_s=1, retries=0,
                        user_id=user_id, checkpoint_directory=Path(temp_dir), checkpoint_scope="test",
                    )
                self.assertEqual(mock_execute.call_count, 2)
                self.assertEqual(mock_execute.call_args.kwargs["user_id"], "user-b")

    def test_backend_routing_and_failed_command_redaction(self):
        import subprocess

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts_dir, *sys.path]):
            from scripts.run_regression_v2 import _run_cmd, _stage1_script

        self.assertEqual(_stage1_script({}), "answer_with_context_RAG_v2.py")
        self.assertEqual(_stage1_script({"backend": "eval_runs"}), "answer_with_context_RAG_v2.0api.py")
        with self.assertRaises(ValueError):
            _stage1_script({"backend": "unknown"})
        with self.assertRaises(subprocess.CalledProcessError) as error:
            _run_cmd([sys.executable, "-c", "raise SystemExit(1)", "--access-token", "secret-test-value"])
        self.assertNotIn("secret-test-value", str(error.exception))


if __name__ == "__main__":
    unittest.main()
