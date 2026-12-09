import importlib.util
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


def load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ANSWER_SCRIPT = load_script("answer_with_context_RAG")

# run_regression imports report aggregation helpers that require optional
# Excel dependencies. They are irrelevant to Stage3 routing unit tests.
csv_helpers = types.ModuleType("csv_test_files")
csv_helpers.process_summary = lambda *args, **kwargs: None
csv_helpers.SCORES_DIR_KEYWORDS = ["scores"]
sys.modules["csv_test_files"] = csv_helpers
metric_helpers = types.ModuleType("aggregate_metric_scores")
metric_helpers.write_knowledgebase_metric_summary = lambda *args, **kwargs: None
sys.modules["aggregate_metric_scores"] = metric_helpers
RUNNER = load_script("run_regression")
RUNNER_V2 = load_script("run_regression_v2")
COPY_EVALUATOR = load_script("evaluate_citation_quality")
VIDEO_EVALUATOR = load_script("evaluate_video_qa")
matplotlib_stub = types.ModuleType("matplotlib")
pyplot_stub = types.ModuleType("matplotlib.pyplot")
matplotlib_stub.pyplot = pyplot_stub
sys.modules["matplotlib"] = matplotlib_stub
sys.modules["matplotlib.pyplot"] = pyplot_stub
REPORT = load_script("generate_report")


class VideoCitationMergeTests(unittest.TestCase):
    def test_delivery_metric_alias_is_supported(self):
        self.assertEqual(RUNNER_V2._normalize_stage3_metrics(["delivery"]), ["delivery"])

    def test_trace_metric_alias_is_supported(self):
        self.assertEqual(RUNNER_V2._normalize_stage3_metrics(["trace_metrics"]), ["trace_metrics"])
        self.assertEqual(RUNNER_V2._normalize_stage3_metrics(["understanding"]), ["trace_metrics"])

    def test_stage3_output_columns_route_to_their_evaluators(self):
        configured = ["search_evidence_recall", "intent_prediction_score"]

        self.assertEqual(
            RUNNER_V2._normalize_stage3_metrics(configured),
            ["reference_evidence", "trace_metrics"],
        )
        self.assertEqual(
            RUNNER_V2._stage3_metric_column_selections(configured),
            {
                "reference_evidence": {"search_evidence_recall"},
                "trace_metrics": {"intent_prediction_score"},
            },
        )
        job = RUNNER_V2._stage3_evaluator_job(
            Path("input.csv"),
            Path("output.csv"),
            "trace_metrics",
            RUNNER_V2._stage3_metric_column_selections(configured),
        )
        self.assertEqual(job["评测指标"], "intent_prediction_score")
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "batch.csv"
            RUNNER_V2._write_eval_config([job], config_path)
            generated = pd.read_csv(config_path, encoding="utf-8-sig")
        self.assertEqual(generated.loc[0, "评测指标"], "intent_prediction_score")

    def test_temporal_logic_metric_alias_is_supported(self):
        self.assertEqual(RUNNER_V2._normalize_stage3_metrics(["temporal_logic"]), ["temporal_logic"])

    def test_citation_type_config_is_forwarded_to_evaluator(self):
        self.assertEqual(
            RUNNER_V2._citation_type_args({"citation_types": ["text", "image"]}),
            ["--citation-types", "text", "image"],
        )
        with self.assertRaises(ValueError):
            RUNNER_V2._citation_type_args({"citation_types": ["audio"]})

    def test_unselected_citation_score_is_preserved(self):
        merged = COPY_EVALUATOR._merge_selected_citation_scores(
            {"video_citation_score": 0.6},
            {"video_citation_score": None, "image_citation_score": 0.8},
            {"image"},
        )
        self.assertEqual(merged["video_citation_score"], 0.6)
        self.assertEqual(merged["image_citation_score"], 0.8)

    def test_expertbuddy_stage3_metric_groups_are_supported(self):
        metrics = [
            "answer_correctness", "citation", "reference_evidence", "delivery",
            "trace_metrics", "temporal_logic", "context_metrics",
            "reliability_metrics", "relevance_metrics", "professionalism_metrics",
            "tool_call",
        ]
        normalized = RUNNER_V2._normalize_stage3_metrics(metrics)
        self.assertEqual(
            normalized,
            [
                "answer_correctness", "citation", "reference_evidence", "delivery",
                "trace_metrics", "temporal_logic", "context_precision",
                "evidence_consistency", "all_citation_completeness",
                "question_coverage", "requirement_alignment", "answer_professionalism",
                "tool_call",
            ],
        )

    def test_citation_quality_routes_nested_source_types(self):
        row = pd.Series(
            {
                "response": "视频证据支持该结论。[1] 文档证据支持该结论。[2]",
                "citations": {
                    "1": {
                        "marker": "[1]",
                        "tool": "video_inspect",
                        "source": {
                            "type": "video",
                            "asset_id": "video-1",
                            "timestamp_start": 10,
                            "timestamp_end": 15,
                        },
                    },
                    "2": {
                        "marker": "[2]",
                        "source": {
                            "type": "document",
                            "segment_content": "文档证据内容",
                        },
                    },
                    "3": {
                        "marker": "[3]",
                        "source": {
                            "type": "image",
                            "anchors": [
                                {"page_image_url": "/media/libraries/lib/assets/image.png"}
                            ],
                        },
                    },
                },
            }
        )
        video_score = COPY_EVALUATOR.CitationScore("[1]", "video", 0.7, {})
        text_score = COPY_EVALUATOR.CitationScore("[2]", "text", 1.0, {})
        image_score = COPY_EVALUATOR.CitationScore("[3]", "image", 0.4, {})

        with patch.object(
            COPY_EVALUATOR, "_score_video_citation", return_value=video_score
        ) as score_video, patch.object(
            COPY_EVALUATOR, "_score_text_citation", return_value=text_score
        ) as score_text:
            with patch.object(
                COPY_EVALUATOR, "_score_image_citation", return_value=image_score
            ) as score_image:
                result = COPY_EVALUATOR.evaluate_row(
                    row,
                    "test-model",
                    resolver=types.SimpleNamespace(roots=[]),
                    segments_dir=Path("segments"),
                    max_workers=1,
                )

        self.assertEqual(result["video_citation_score"], 0.7)
        self.assertEqual(result["text_citation_score"], 1.0)
        self.assertEqual(result["image_citation_score"], 0.4)
        self.assertEqual(result["citation_score"], 0.7)
        score_video.assert_called_once()
        score_text.assert_called_once()
        score_image.assert_called_once()

    def test_citation_type_filter_skips_unselected_modalities(self):
        row = pd.Series(
            {
                "response": "视频证据。[1] 图片证据。[2]",
                "citations": {
                    "1": {"marker": "[1]", "source": {"type": "video"}},
                    "2": {"marker": "[2]", "source": {"type": "image"}},
                },
            }
        )
        image_score = COPY_EVALUATOR.CitationScore("[2]", "image", 0.7, {})

        with patch.object(
            COPY_EVALUATOR,
            "_score_video_citation",
            side_effect=AssertionError("video scoring should be skipped"),
        ) as score_video, patch.object(
            COPY_EVALUATOR, "_score_image_citation", return_value=image_score
        ) as score_image:
            result = COPY_EVALUATOR.evaluate_row(
                row,
                "test-model",
                resolver=types.SimpleNamespace(roots=[]),
                segments_dir=Path("segments"),
                max_workers=1,
                citation_types={"image"},
            )

        self.assertNotIn("video_citation_score", result)
        self.assertEqual(result["image_citation_score"], 0.7)
        self.assertEqual(result["citation_score_scope"], "image")
        score_video.assert_not_called()
        score_image.assert_called_once()

    def test_image_citation_downloads_page_image_url(self):
        citation = {
            "render": {"url": "/media/libraries/lib/assets/asset/document/pages/1.png"}
        }
        response = types.SimpleNamespace(
            headers={"Content-Type": "image/png"},
            content=b"png-bytes",
            raise_for_status=lambda: None,
        )

        with patch.dict("os.environ", {"CITATION_MEDIA_BASE_URL": "https://media.test"}), patch.object(
            COPY_EVALUATOR.requests, "get", return_value=response
        ) as get:
            data_url, error = COPY_EVALUATOR._image_data_url(citation)

        self.assertEqual(error, "")
        self.assertEqual(data_url, "data:image/png;base64,cG5nLWJ5dGVz")
        get.assert_called_once_with(
            "https://media.test/media/libraries/lib/assets/asset/document/pages/1.png",
            timeout=(15, 60),
        )

    def test_image_citation_renders_local_document_page_after_url_404(self):
        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF is required for local document page rendering")

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source_path = root / "asset.docx"
            source_path.write_bytes(b"docx placeholder")
            citation = {
                "source": {
                    "type": "image",
                    "asset_id": "asset",
                    "metadata": {"file_path": "/remote/original.docx"},
                    "anchors": [{"kind": "document_page", "page": 0}],
                },
            }

            def convert_to_pdf(command, **kwargs):
                pdf_path = Path(command[command.index("--outdir") + 1]) / "asset.pdf"
                document = fitz.open()
                document.new_page()
                document.save(pdf_path)
                document.close()
                return types.SimpleNamespace(returncode=0, stderr="")

            with patch.object(COPY_EVALUATOR.shutil, "which", return_value="soffice"), patch.object(
                COPY_EVALUATOR.subprocess, "run", side_effect=convert_to_pdf
            ):
                data_url, error = COPY_EVALUATOR._local_document_page_data_url(
                    citation, [root]
                )

        self.assertEqual(error, "")
        self.assertTrue(data_url.startswith("data:image/png;base64,"))

    def test_missing_image_data_is_unscored_not_zero(self):
        result = COPY_EVALUATOR._score_image_citation(
            {"marker": "[1]", "source": {"type": "image"}},
            "带引用的句子",
            "test-model",
        )

        self.assertIsNone(result.score)
        self.assertIn("missing image URL", result.error)

    def test_v1_request_rid_is_fixed_timestamp_plus_random_hex(self):
        with patch.object(
            ANSWER_SCRIPT.secrets,
            "token_hex",
            return_value="5199b972",
        ) as token_hex:
            rid = ANSWER_SCRIPT.generate_request_rid(
                datetime(2026, 8, 7, 11, 3, 50)
            )

        self.assertEqual(rid, "202608071103505199b972")
        self.assertEqual(len(rid), 22)
        self.assertEqual(
            ANSWER_SCRIPT.trace_id_from_rid(rid),
            "0000000000202608071103505199b972",
        )
        self.assertEqual(len(ANSWER_SCRIPT.trace_id_from_rid(rid)), 32)
        token_hex.assert_called_once_with(4)

    def test_stage1_preserves_markers_and_extracts_video_refs(self):
        video_ref = {
            "video_id": "video-1",
            "segment_start_time": 30,
            "segment_end_time": 60,
        }
        payload = {
            "body": {
                "answer": {
                    "content": "操作发生在这里。[videoref:1:2-6]",
                    "retrieved_contexts": ["context"],
                    "metadata": {"video_refs": [video_ref]},
                }
            }
        }

        content, contexts, video_refs = ANSWER_SCRIPT._extract_api_answer(payload)

        self.assertEqual(content, "操作发生在这里。[videoref:1:2-6]")
        self.assertEqual(contexts, ["context"])
        self.assertEqual(video_refs, [video_ref])

    def test_stage1_always_creates_video_refs_column(self):
        frame = pd.DataFrame([{"user_input": "question"}])

        result = ANSWER_SCRIPT.ensure_result_columns(frame)

        self.assertIn("video_refs", result.columns)
        self.assertIn("trace_id", result.columns)

    def test_1_0_metrics_split_citation_from_regular_metrics(self):
        regular, citation = RUNNER._split_1_0_stage3_metrics(
            ["answer_correctness", "context_metrics", "citation"]
        )

        self.assertEqual(regular, ["answer_correctness", "context_metrics"])
        self.assertTrue(citation)

    def test_video_evaluator_parses_stage1_marker(self):
        refs = VIDEO_EVALUATOR.parse_video_refs(
            "操作发生在这里。[videoref:2:12-17]"
        )

        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].video_index, 2)
        self.assertEqual((refs[0].start_sec, refs[0].end_sec), (12, 17))

    def test_merged_video_datasets_enable_citation(self):
        for dataset in ("清洗灶台", "菠萝咕咾肉", "N9020B"):
            config_path = PROJECT_ROOT / "config" / dataset / "testset.pipeline.yaml"
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["evaluation_version"], "1.0")
            self.assertIn("citation", config["stage3_evaluate"]["metrics"])
            self.assertTrue(config["stage3_evaluate"]["video_roots"])

    def test_stage4_loads_citation_scores_without_answer_correctness(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "混合1.csv"
            pd.DataFrame(
                [
                    {
                        "user_input": "question",
                        "trace_id": "0000000000202608071103505199b972",
                        "response": "answer [videoref:1:0-2]",
                        "video_reference_accuracy": 1.0,
                        "citation_score": 0.8,
                    }
                ]
            ).to_csv(csv_path, index=False, encoding="utf-8-sig")

            loaded = REPORT.load_scores(
                csv_path,
                REPORT.ParsedName(method="混合", round_id=1),
            )

        self.assertNotIn("answer_correctness", loaded.columns)
        self.assertEqual(
            loaded.loc[0, "trace_id"],
            "0000000000202608071103505199b972",
        )
        self.assertEqual(loaded.loc[0, "video_reference_accuracy"], 1.0)
        self.assertEqual(loaded.loc[0, "citation_score"], 0.8)

    def test_v1_stage4_error_analysis_matches_v2_optional_scores(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            scores_dir = Path(tmp_dir) / "scores"
            output_dir = Path(tmp_dir) / "analysis"
            scores_dir.mkdir()
            pd.DataFrame(
                [
                    {
                        "user_input": "question",
                        "response": "answer",
                        "reference": "reference",
                        "trace_id": "0000000000202608071103505199b972",
                        "citation_score": 0.2,
                    }
                ]
            ).to_csv(
                scores_dir / "混合1.csv",
                index=False,
                encoding="utf-8-sig",
            )

            records = RUNNER._load_selected_mixed_scores(scores_dir)
            citation_path = output_dir / "引用低分错题集.csv"
            RUNNER._write_citation_low_score_csv(
                records,
                None,
                citation_path,
            )

            written = pd.read_csv(citation_path, encoding="utf-8-sig")

        self.assertIsNone(records["question"].answer_correctness)
        self.assertEqual(records["question"].citation_score, 0.2)
        self.assertEqual(len(written), 1)
        self.assertEqual(
            written.loc[0, "trace_id"],
            "0000000000202608071103505199b972",
        )
        self.assertEqual(written.loc[0, "citation_score"], 0.2)

    def test_v2_wrong_answer_csv_preserves_langfuse_trace_id(self):
        trace_id = "238f069d789deeaa7e230d7bb2d488bf"
        with tempfile.TemporaryDirectory() as tmp_dir:
            scores_dir = Path(tmp_dir) / "scores"
            scores_dir.mkdir()
            pd.DataFrame(
                [
                    {
                        "user_input": "question",
                        "trace_id": trace_id,
                        "response": "wrong answer",
                        "reference": "reference",
                        "answer_correctness": 0.1,
                    }
                ]
            ).to_csv(scores_dir / "混合1.csv", index=False, encoding="utf-8-sig")

            records = RUNNER_V2._load_selected_mixed_scores(scores_dir)
            output_csv = Path(tmp_dir) / "回答正确性低分错题集.csv"
            RUNNER_V2._write_answer_low_score_csv(records, None, output_csv)
            written = pd.read_csv(output_csv, dtype={"trace_id": "string"})

        self.assertEqual(records["question"].trace_id, trace_id)
        self.assertEqual(written.loc[0, "trace_id"], trace_id)

    def test_v2_mixed_correctness_uses_original_selection_rule(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            scores_dir = Path(tmp_dir)
            for round_id, score in [(1, 0.0), (3, 0.2), (7, 0.9)]:
                pd.DataFrame([{
                    "user_input": "question",
                    "response": "answer",
                    "reference": "reference",
                    "trace_id": f"trace-{round_id}",
                    "answer_correctness(mode=conclusion)": score,
                    "citation_score": 0.5,
                }]).to_csv(scores_dir / f"混合{round_id}.csv", index=False)
            pd.DataFrame([{
                "user_input": "question",
                "response": "answer",
                "reference": "reference",
                "answer_correctness(mode=conclusion)": None,
            }]).to_csv(scores_dir / "混合9.csv", index=False)

            record = RUNNER_V2._load_selected_mixed_scores(scores_dir)["question"]
            review_path = scores_dir / "review.csv"
            RUNNER_V2._write_answer_review_csv({"question": record}, review_path)
            review = pd.read_csv(review_path)

        self.assertEqual(record.answer_correctness, 0.15)
        self.assertEqual(record.all_round_scores, [0.1, 0.2, 0.9])
        self.assertEqual(record.trace_id, "trace-1")
        self.assertEqual(record.citation_score, 0.5)
        self.assertEqual(len(review), 1)

    def test_v2_two_round_selection_uses_original_rounding(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            scores_dir = Path(tmp_dir)
            for round_id, score in [(2, 0.0), (5, 0.5999)]:
                pd.DataFrame([{
                    "user_input": "question",
                    "response": "answer",
                    "reference": "reference",
                    "answer_correctness": score,
                }]).to_csv(scores_dir / f"混合{round_id}.csv", index=False)
            records = RUNNER_V2._load_selected_mixed_scores(scores_dir)
            output_path = scores_dir / "wrong.csv"
            RUNNER_V2._write_answer_low_score_csv(records, None, output_path)
            wrong_answers = pd.read_csv(output_path)

        self.assertEqual(records["question"].answer_correctness, 0.4499)
        self.assertEqual(len(wrong_answers), 0)


if __name__ == "__main__":
    unittest.main()
