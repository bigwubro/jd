"""Semantic document/image evidence and video time scoring for reference evidence."""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from contextlib import closing
from typing import Any

import psycopg2
from psycopg2 import sql

try:
    from scripts.evaluation_models import get_evaluation_model
    from scripts.evaluate_trace_metrics import _call_plan_flow_judge
    from scripts.evaluate_context_rule import _parse_context_messages, _loads_jsonish_deep
    from scripts import evaluate_reference_evidence as ref
except ModuleNotFoundError:
    from evaluation_models import get_evaluation_model
    from evaluate_trace_metrics import _call_plan_flow_judge
    from evaluate_context_rule import _parse_context_messages, _loads_jsonish_deep
    import evaluate_reference_evidence as ref


def _context_search_summaries(value: Any) -> list[dict[str, Any]] | None:
    messages = _parse_context_messages(value)
    if messages is None:
        return None
    calls: dict[str, dict[str, Any]] = {}
    responses: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for message in messages:
        for call in message.get('tool_calls') or []:
            if not isinstance(call, dict):
                continue
            function = call.get('function')
            if not isinstance(function, dict) or function.get('name') != 'knowledge_search':
                continue
            call_id = str(call.get('id') or '').strip()
            if not call_id or call_id in calls:
                raise ValueError('search_call_id_missing_or_duplicate')
            arguments = _loads_jsonish_deep(function.get('arguments'))
            calls[call_id] = arguments if isinstance(arguments, dict) else {}
        call_id = str(message.get('tool_call_id') or '').strip()
        if call_id:
            responses[call_id].append(message)
    summaries = []
    failures = {'failed', 'failure', 'error', 'timeout', 'timed_out', 'cancelled', 'canceled'}
    for call_id, arguments in calls.items():
        matched = responses.get(call_id, [])
        if not matched:
            raise ValueError('search_response_missing')
        if len(matched) != 1:
            raise ValueError('search_response_duplicate')
        response = matched[0]
        content = _loads_jsonish_deep(response.get('content'))
        if not isinstance(content, dict):
            raise ValueError('search_response_invalid')
        if any(str(value or '').strip().lower() in failures for value in
               (response.get('status'), content.get('status'), content.get('code'))):
            continue
        data = content.get('data') if isinstance(content.get('data'), dict) else content
        evidence = data.get('evidence_ids')
        if evidence is None:
            evidence = data.get('evidence')
        if not isinstance(evidence, list):
            raise ValueError('search_response_candidates_missing')
        result_metadata = data.get('metadata') if isinstance(data.get('metadata'), dict) else {}
        result_count = result_metadata.get('result_count')
        if result_count is not None and (not isinstance(result_count, int) or result_count != len(evidence)):
            raise ValueError('search_response_candidates_incomplete')
        candidates = []
        for item in evidence:
            if isinstance(item, dict):
                item_id = item.get('chunk_id') or item.get('id') or item.get('evidence_id')
                candidate = dict(item)
            else:
                item_id = item
                candidate = {}
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError('search_candidate_id_missing')
            candidate.setdefault('id', item_id.strip())
            candidate.setdefault('chunk_id', item_id.strip())
            candidates.append(candidate)
        summaries.append({'call_id':call_id, 'query':arguments.get('query'),
                          'library_id':arguments.get('library_id'), 'candidates':candidates})
    return summaries


def _read_candidate_sources(ids: set[str]) -> dict[str, dict[str, Any]]:
    if not ids:
        return {}
    schema = os.getenv('RETRIEVAL_POSTGRES_SCHEMA') or 'hyperrag_kg'
    table = os.getenv('RETRIEVAL_POSTGRES_TABLE') or 'kg_chunk_vectors'
    id_column = os.getenv('RETRIEVAL_POSTGRES_ID_COLUMN') or 'item_id'
    content_column = os.getenv('RETRIEVAL_POSTGRES_CONTENT_COLUMN') or 'content'
    query = sql.SQL('SELECT {id}, file_path, {content} FROM {schema}.{table} WHERE {id} = ANY(%s)').format(
        id=sql.Identifier(id_column), content=sql.Identifier(content_column),
        schema=sql.Identifier(schema), table=sql.Identifier(table))
    with closing(psycopg2.connect(
        host=os.getenv('RETRIEVAL_POSTGRES_HOST') or os.getenv('POSTGRES_HOST'),
        port=os.getenv('RETRIEVAL_POSTGRES_PORT') or os.getenv('POSTGRES_PORT', '15432'),
        user=os.getenv('RETRIEVAL_POSTGRES_USER') or os.getenv('POSTGRES_USER'),
        password=os.getenv('RETRIEVAL_POSTGRES_PASSWORD') or os.getenv('POSTGRES_PASSWORD'),
        dbname=os.getenv('RETRIEVAL_POSTGRES_DATABASE') or 'viknow_platform_knowledge',
        connect_timeout=8, options='-c default_transaction_read_only=on -c statement_timeout=10000',
    )) as conn, conn.cursor() as cur:
        chunks: dict[str, tuple[Any, Any]] = {}
        for start in range(0, len(ids), 500):
            cur.execute(query, (sorted(ids)[start:start + 500],))
            for item_id, file_path, content in cur.fetchall():
                item_id = str(item_id)
                if item_id in chunks:
                    raise ValueError('ambiguous_chunk_id')
                chunks[item_id] = (file_path, content)
        if set(chunks) != ids:
            raise ValueError('chunk_source_missing')
        paths_by_id: dict[str, list[str]] = {}
        for item_id, (file_path, _) in chunks.items():
            parsed = _loads_jsonish_deep(file_path)
            paths = parsed if isinstance(parsed, list) else [file_path]
            paths_by_id[item_id] = [str(path) for path in paths if path]
        paths = sorted({path for values in paths_by_id.values() for path in values})
        assets: dict[str, set[str]] = defaultdict(set)
        titles: dict[str, set[str]] = defaultdict(set)
        for start in range(0, len(paths), 500):
            cur.execute('SELECT file_path, asset_id, file_data FROM public.hyperrag_asset_status WHERE file_path = ANY(%s)',
                        (paths[start:start + 500],))
            for file_path, asset_id, file_data in cur.fetchall():
                if asset_id:
                    assets[str(file_path)].add(str(asset_id))
                title = ref._file_data_title(file_data)
                if title:
                    titles[str(file_path)].add(title)
        result = {}
        for item_id, (_, content) in chunks.items():
            paths = paths_by_id[item_id]
            asset_ids = {asset for path in paths for asset in assets.get(path, set())}
            source_titles = {title for path in paths for title in titles.get(path, set())}
            result[item_id] = {
                'asset_id': next(iter(asset_ids)) if len(asset_ids) == 1 else '',
                'title': next(iter(source_titles)) if len(source_titles) == 1 else '',
                'source_asset_ids': sorted(asset_ids),
                'source_titles': sorted(source_titles),
                'content': content,
                'file_paths': paths,
            }
        return result


def _enrich_context_candidates(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = {str(candidate['chunk_id']) for summary in summaries for candidate in summary['candidates']}
    sources = _read_candidate_sources(ids)
    enriched = []
    for summary in summaries:
        candidates = []
        for candidate in summary['candidates']:
            source = sources[str(candidate['chunk_id'])]
            item = dict(candidate)
            item.setdefault('asset_id', source['asset_id'])
            item['source_asset_ids'] = source['source_asset_ids']
            item['source_titles'] = source['source_titles']
            if source['title']:
                item.setdefault('file_data_title', source['title'])
                item.setdefault('title', source['title'])
            paths = source['file_paths']
            video = any(re.search(r'\.(?:mp4|mov|avi|mkv|webm|m4v)(?:$|[?#])', path, re.I) for path in paths)
            if video:
                content = str(source.get('content') or '')
                context = re.split(r'(?im)^\s*#{2,3}\s*chunk\s*text\s*$', content, maxsplit=1)[0]
                matches = re.findall(r'(?:视频|video)[^\n\d]{0,20}(\d+(?:\.\d+)?)\s*(?:秒|s(?:ec(?:onds?)?)?)?\s*(?:到|至|[-~]|to)\s*(\d+(?:\.\d+)?)\s*(?:秒|s(?:ec(?:onds?)?)?)', context, re.I)
                ranges = {(float(start), float(end)) for start, end in matches if float(end) > float(start)}
                if len(ranges) == 1 and not item.get('time_range'):
                    start, end = next(iter(ranges))
                    item['time_range'] = {'start_seconds':start, 'end_seconds':end}
            candidates.append(item)
        enriched.append({**summary, 'candidates':candidates})
    return enriched


def prepare_search_metadata(row: Any, metadata: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    context = _context_search_summaries(row.get('context'))
    summaries = metadata.get('search_result_summaries')
    references, _ = ref._parse_reference_locations(row)
    docs, _ = _doc_gold(row)
    needs_source_identity = bool(references['video'] or docs)
    if isinstance(summaries, list) and needs_source_identity:
        candidates_to_enrich = []
        for summary in summaries:
            if not isinstance(summary, dict) or not isinstance(summary.get('candidates'), list):
                continue
            for candidate in summary['candidates']:
                if not isinstance(candidate, dict):
                    continue
                item_id = candidate.get('chunk_id') or candidate.get('id') or candidate.get('evidence_id')
                if not item_id:
                    continue
                candidates_to_enrich.append({
                    'id': str(item_id), 'chunk_id': str(item_id),
                })
        if candidates_to_enrich:
            recovered = _enrich_context_candidates([{'candidates':candidates_to_enrich}])[0]['candidates']
            recovered_by_id = {candidate['id']:candidate for candidate in recovered}
            enriched_summaries = []
            for summary in summaries:
                if not isinstance(summary, dict) or not isinstance(summary.get('candidates'), list):
                    enriched_summaries.append(summary)
                    continue
                enriched_candidates = []
                for candidate in summary['candidates']:
                    if not isinstance(candidate, dict):
                        enriched_candidates.append(candidate)
                        continue
                    item_id = str(candidate.get('chunk_id') or candidate.get('id') or candidate.get('evidence_id'))
                    source = recovered_by_id.get(item_id, {})
                    merged = {**source, **candidate}
                    for source_key in ('source_asset_ids', 'source_titles'):
                        if source.get(source_key):
                            merged[source_key] = source[source_key]
                    if source.get('title'):
                        merged['file_data_title'] = source['title']
                    if source.get('time_range') and not candidate.get('time_range'):
                        merged['time_range'] = source['time_range']
                    enriched_candidates.append(merged)
                enriched_summaries.append({**summary, 'candidates': enriched_candidates})
            summaries = enriched_summaries
            metadata = {**metadata, 'search_result_summaries':summaries}
            metadata = {**metadata, 'search_result_summaries':summaries}
    if context is None:
        return metadata, None
    by_id: dict[str, dict[str, Any]] = {}
    for summary in summaries if isinstance(summaries, list) else []:
        if not isinstance(summary, dict):
            continue
        for candidate in summary.get('candidates') or []:
            if not isinstance(candidate, dict):
                continue
            for value in (candidate.get('id'), candidate.get('chunk_id'), candidate.get('evidence_id')):
                if value:
                    by_id[str(value)] = candidate
    missing = [
        {**summary, 'candidates':[candidate for candidate in summary['candidates']
                                  if str(candidate['id']) not in by_id]}
        for summary in context
    ]
    if any(summary['candidates'] for summary in missing):
        for summary in _enrich_context_candidates(missing):
            for candidate in summary['candidates']:
                by_id[str(candidate['id'])] = candidate
    ranking = [{**summary, 'candidates':[{**candidate, **by_id[str(candidate['id'])]}
                                         for candidate in summary['candidates']]}
               for summary in context]
    if not isinstance(summaries, list) or not summaries or (
        not any(isinstance(summary, dict) and summary.get('candidates') for summary in summaries)
        and any(summary['candidates'] for summary in ranking)
    ):
        metadata = {**metadata, 'search_result_summaries':ranking}
    return metadata, ranking


def _read_chunks(ids: set[str]) -> dict[str, str]:
    if not ids:
        return {}
    schema = os.getenv('RETRIEVAL_POSTGRES_SCHEMA') or 'hyperrag_kg'
    table = os.getenv('RETRIEVAL_POSTGRES_TABLE') or 'kg_chunk_vectors'
    id_column = os.getenv('RETRIEVAL_POSTGRES_ID_COLUMN') or 'item_id'
    content_column = os.getenv('RETRIEVAL_POSTGRES_CONTENT_COLUMN') or 'content'
    query = sql.SQL(
        'SELECT {id_column}, {content_column} FROM {schema}.{table} '
        'WHERE {id_column} = ANY(%s)'
    ).format(
        id_column=sql.Identifier(id_column),
        content_column=sql.Identifier(content_column),
        schema=sql.Identifier(schema),
        table=sql.Identifier(table),
    )
    with closing(psycopg2.connect(
        host=os.getenv('RETRIEVAL_POSTGRES_HOST') or os.getenv('POSTGRES_HOST'),
        port=os.getenv('RETRIEVAL_POSTGRES_PORT') or os.getenv('POSTGRES_PORT', '15432'),
        user=os.getenv('RETRIEVAL_POSTGRES_USER') or os.getenv('POSTGRES_USER'),
        password=os.getenv('RETRIEVAL_POSTGRES_PASSWORD') or os.getenv('POSTGRES_PASSWORD'),
        dbname=os.getenv('RETRIEVAL_POSTGRES_DATABASE') or 'viknow_platform_knowledge',
        connect_timeout=8, options='-c default_transaction_read_only=on -c statement_timeout=10000',
    )) as conn, conn.cursor() as cur:
        result: dict[str, str] = {}
        for start in range(0, len(ids), 500):
            batch = sorted(ids)[start:start + 500]
            cur.execute(query, (batch,))
            for item_id, content in cur.fetchall():
                item_id = str(item_id)
                if item_id in result:
                    raise ValueError('ambiguous_chunk_id')
                if content is not None and str(content).strip():
                    result[item_id] = str(content)
        if set(result) != ids:
            raise ValueError('chunk_content_missing')
        return result


def _doc_gold(row: Any) -> tuple[list[dict[str, Any]], list[str]]:
    docs = []
    errors = []
    for raw in ref._reference_items(row.get('reference_contexts')):
        item = ref._jsonish(raw)
        if item is None and isinstance(raw, str):
            item = raw.strip()
        if isinstance(item, str):
            if ref._TIME_RANGE_RE.search(item):
                continue
            if item.strip():
                errors.append('reference_title_missing')
        elif isinstance(item, dict) and ref._annotation_modality(item, row) == 'document':
            text = ref._first_nonempty(item.get('context'), item.get('evidence_text'), item.get('text'), item.get('content'))
            identity = ref._source_identity(item, row)
            if not text:
                errors.append('reference_context_missing')
                continue
            if identity.get('identity_type') not in {'title', 'asset_id'}:
                errors.append('reference_title_missing')
                continue
            docs.append({'text': str(text), **identity})
    unique_docs = []
    seen = set()
    for item in docs:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            unique_docs.append(item)
            seen.add(key)
    return unique_docs, sorted(set(errors))


def _retrieval_source_matches(gold: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """Prefer source-title matches; allow numbered copies and fall back to asset IDs."""
    if ref._asset_matches(gold, candidate):
        return True
    gold_source = gold.get('source') if isinstance(gold.get('source'), dict) else {}
    candidate_source = candidate.get('source') if isinstance(candidate.get('source'), dict) else {}
    gold_title = ref._first_nonempty(*(source.get(key) for source in (gold, gold_source)
                                      for key in ('title', 'file_name', 'document_name', 'file_data_title')),
                                    ref._file_data_title(gold_source.get('file_data')))
    titles = candidate.get('source_titles') or []
    if not isinstance(titles, (list, tuple, set)):
        titles = [titles]
    titles = [*titles, *(source.get(key) for source in (candidate, candidate_source)
                         for key in ('file_data_title', 'title', 'file_name', 'document_name')),
              ref._file_data_title(candidate_source.get('file_data'))]

    def parts(value: Any) -> tuple[str, bool]:
        text = ref._normalize_asset_id(value)
        base, count = re.subn(r'\s*[（(]\s*\d+\s*[）)](?=(?:\.[a-zA-Z0-9]+)?(?:[?#].*)?$)', '', text)
        return ref._normalize_filename(base), bool(count)

    base, gold_is_copy = parts(gold_title)
    if not base:
        return False
    return any(other == base and gold_is_copy != is_copy
               for other, is_copy in (parts(title) for title in titles))


def _video_retrieval_gold_matches(positions: list[dict[str, Any]], gold: dict[str, Any]) -> bool:
    """Use the existing video time rule after checking retrieval source identity."""
    for position in positions:
        if position.get('modality') != 'video' or not _retrieval_source_matches(gold, position):
            continue
        # Identity has already been checked; reuse the existing time scoring rule.
        matched_gold = {**gold, 'asset_id': '__matched_retrieval_source__'}
        matched_position = {**position, 'asset_id': '__matched_retrieval_source__',
                            'source_asset_ids': ['__matched_retrieval_source__']}
        if ref._video_citation_score(matched_gold, matched_position) >= 0.7:
            return True
    return False


def _is_video(candidate: dict[str, Any]) -> bool:
    if isinstance(candidate.get('time_range'), dict):
        return True
    segments = candidate.get('segments')
    if isinstance(segments, list) and any(isinstance(s, dict) and isinstance(s.get('time_range'), dict) for s in segments):
        return True
    if str(candidate.get('modality') or candidate.get('type') or '').lower() in {'video', 'video_clip'}:
        return True
    titles = [candidate.get('file_data_title'), candidate.get('title'), candidate.get('file_name')]
    titles.extend(candidate.get('source_titles') or [])
    return any(re.search(r'\.(?:mp4|mov|avi|mkv|webm|m4v)(?:$|[?#])', str(title or ''), re.I) for title in titles)


def _document_citations(metadata: dict[str, Any]) -> tuple[list[dict[str, str]], bool]:
    review = metadata.get('answer_review')
    citations = review.get('citations') if isinstance(review, dict) else None
    if not isinstance(citations, dict):
        citations = metadata.get('citations')
    if not isinstance(citations, dict):
        # An absent citations payload cannot establish that the answer has no citations.
        return [], True
    result = []
    missing = False
    chunk_by_alias: dict[str, set[str]] = defaultdict(set)
    for summary in metadata.get('search_result_summaries') or []:
        if not isinstance(summary, dict):
            continue
        for candidate in summary.get('candidates') or []:
            if not isinstance(candidate, dict) or _is_video(candidate):
                continue
            chunk_id = str(candidate.get('chunk_id') or candidate.get('id') or '').strip()
            if chunk_id:
                for alias in (candidate.get('chunk_id'), candidate.get('id'), candidate.get('evidence_id')):
                    if alias:
                        chunk_by_alias[str(alias)].add(chunk_id)

    def add_document_citation(source: dict[str, Any], citation: dict[str, Any], anchor: dict[str, Any]) -> bool:
        source_metadata = source.get('metadata') if isinstance(source.get('metadata'), dict) else {}
        raw_id = (anchor.get('chunk_id') or source_metadata.get('chunk_id') or source.get('chunk_id')
                  or anchor.get('evidence_id') or source.get('evidence_id')
                  or citation.get('chunk_id') or citation.get('evidence_id'))
        if not raw_id:
            return False
        candidates = chunk_by_alias.get(str(raw_id), set())
        if len(candidates) > 1:
            return False
        chunk_id = next(iter(candidates)) if candidates else str(raw_id)
        result.append({
            'chunk_id': chunk_id,
            'asset_id': str(source.get('asset_id') or source.get('assetID') or anchor.get('asset_id') or ''),
            'title': ref._normalize_asset_id(source.get('title') or anchor.get('title')),
            'file_data_title': ref._file_data_title(source.get('file_data') or anchor.get('file_data')),
        })
        return True

    for citation in citations.values():
        if not isinstance(citation, dict):
            missing = True
            continue
        source = citation.get('source') if isinstance(citation.get('source'), dict) else {}
        anchors = source.get('anchors') if isinstance(source.get('anchors'), list) else citation.get('anchors', [])
        if not isinstance(anchors, list) or not anchors:
            source_type = str(source.get('type') or '').lower()
            tool = str(citation.get('tool') or '').lower()
            if source_type in {'video', 'video_clip'} or tool in {'video_inspect', 'list_video_segment'}:
                continue
            if not add_document_citation(source, citation, {}):
                missing = True
            continue
        for anchor in anchors:
            if not isinstance(anchor, dict):
                missing = True
                continue
            kind = str(anchor.get('kind') or '').lower()
            if kind == 'video_clip':
                continue
            if not add_document_citation(source, citation, anchor):
                missing = True
    return result, missing


def _judge(payload: dict[str, Any], task: str) -> dict[str, Any]:
    if os.getenv('RETRIEVAL_EXTERNAL_JUDGE_APPROVED', '').strip().lower() != 'true':
        raise ValueError('external_retrieval_judge_not_approved')
    system = (
        '你是严格的检索证据评测裁判。只返回 JSON。'
        'gold 列表只包含文档/图片证据，序号从 0 开始。'
        'chunk_gold 为每个 chunk_id 对应的、内容充分支持的文档/图片 context gold 序号列表。'
        '视频证据不在 gold 列表中，不要为视频片段返回序号；视频由时间位置规则单独评分。'
        '不确定时返回 uncertain=true；数字、型号、否定、条件必须一致。'
        '返回 {"uncertain":false,"chunk_gold":{"id":[0]}}，'
        '每个输入 chunk 都必须返回，即使是空列表。'
    )
    return _call_plan_flow_judge([{'role':'system','content':system}, {'role':'user','content':json.dumps(payload, ensure_ascii=False)}], get_evaluation_model(), step=task, max_retries=2, request_timeout=120)


def _with_candidate_source(candidate: dict[str, Any], source: dict[str, Any] | None) -> dict[str, Any]:
    enriched = dict(candidate)
    if not isinstance(source, dict):
        return enriched
    raw_asset = ref._normalize_asset_id(candidate.get('asset_id') or candidate.get('assetID') or candidate.get('assetId') or candidate.get('document_id'))
    source_assets = {raw_asset} if raw_asset else set(source.get('source_asset_ids') or [])
    source_titles = set(source.get('source_titles') or [])
    raw_title = ref._normalize_asset_id(candidate.get('file_data_title') or ref._file_data_title(candidate.get('file_data')))
    if raw_title:
        source_titles.add(raw_title)
    enriched['source_asset_ids'] = sorted(source_assets)
    enriched['source_titles'] = sorted(source_titles)
    if not enriched.get('asset_id') and source.get('asset_id'):
        enriched['asset_id'] = source['asset_id']
    if source.get('title'):
        enriched['file_data_title'] = source['title']
        if not enriched.get('title'):
            enriched['title'] = source['title']
    return enriched


def evaluate(row: Any, metadata: dict[str, Any], ranking_summaries: list[dict[str, Any]] | None = None, *, retrieval_only: bool = False) -> dict[str, Any]:
    docs, doc_errors = _doc_gold(row)
    if doc_errors:
        raise ValueError(doc_errors[0])
    refs, _ = ref._parse_reference_locations(row)
    videos = []
    seen_videos = set()
    for video in refs['video']:
        source_key = ref._normalize_filename(video.get('title'))
        if not source_key and video.get('asset_id'):
            source_key = 'asset:' + str(video['asset_id'])
        key = (
            source_key, video['start'], video['end'],
        )
        if key not in seen_videos:
            videos.append(video)
            seen_videos.add(key)
    gold = [{'modality':'document', **doc} for doc in docs] + [{'modality':'video', **v} for v in videos]
    if not gold:
        return {'status':'not_applicable', 'reason':'gold_evidence_missing'}
    summaries = metadata.get('search_result_summaries')
    if not isinstance(summaries, list):
        if isinstance(metadata.get('tool_call_records'), list):
            summaries = []
        else:
            raise ValueError('search_results_missing')
    candidates = []
    for summary in summaries:
        if not isinstance(summary, dict) or not isinstance(summary.get('candidates'), list):
            raise ValueError('candidate_order_missing')
        seq = summary['candidates']
        if summary.get('truncated') is True or summary.get('complete') is False or (summary.get('candidate_count') is not None and int(summary['candidate_count']) != len(seq)):
            raise ValueError('search_results_incomplete')
        candidates.append(seq)
    search_call_count = len(candidates)
    if ranking_summaries is not None:
        for summary in ranking_summaries:
            candidates.append(summary['candidates'])
        summaries = [*summaries, *ranking_summaries]
    ids = set()
    source_ids = set()
    for seq in candidates:
        for item in seq:
            if not isinstance(item, dict):
                raise ValueError('candidate_invalid')
            chunk_id = str(item.get('chunk_id') or item.get('id') or item.get('evidence_id') or '').strip()
            if chunk_id:
                source_ids.add(chunk_id)
            if docs and not _is_video(item):
                if not chunk_id:
                    raise ValueError('document_chunk_id_missing')
                ids.add(chunk_id)
    chunks = _read_chunks(ids)
    citation_metadata = metadata
    if not isinstance(metadata.get('citations'), dict):
        fallback_citations = ref._jsonish(row.get('citations'))
        if isinstance(fallback_citations, dict):
            citation_metadata = {**metadata, 'citations': fallback_citations}
    citations, citation_missing = ([], True) if retrieval_only else _document_citations(citation_metadata)
    citation_ids = {c['chunk_id'] for c in citations} - ids
    source_ids.update(citation_ids)
    if docs and citation_ids:
        try:
            chunks.update(_read_chunks(citation_ids))
        except Exception:
            citation_missing = True
    source_map = {}
    if source_ids and any(g.get('identity_type') in {'title', 'asset_id'} for g in gold):
        source_map = _read_candidate_sources(source_ids)
    # The semantic judge scores document chunks only. Keep its local document
    # gold indices separate from the combined document/video gold indices used
    # by retrieval and citation scoring below.
    document_gold_indices = [
        index for index, item in enumerate(gold)
        if item['modality'] == 'document'
    ]
    gold_for_judge = [
        {'modality':'document', 'text':gold[index]['text']}
        for index in document_gold_indices
    ]
    payload = {'question':str(row.get('user_input') or ''), 'reference_answer':str(row.get('reference') or ''),
               'gold':gold_for_judge, 'chunks':chunks}
    def validated(value: Any, maximum: int) -> set[int]:
        if not isinstance(value, list) or any(type(i) is not int or i < 0 or i >= maximum for i in value):
            raise ValueError('semantic_judgment_incomplete')
        return set(value)
    if docs and chunks:
        judgment = _judge(payload, 'semantic_retrieval')
        if judgment.get('uncertain') is not False:
            raise ValueError('semantic_judgment_uncertain')
        chunk_gold = judgment.get('chunk_gold')
        if not isinstance(chunk_gold, dict):
            raise ValueError('semantic_judgment_invalid')
        cmap = {
            cid: {
                document_gold_indices[index]
                for index in validated(chunk_gold.get(cid), len(document_gold_indices))
            }
            for cid in chunks
        }
    else:
        # Video matching is location based; documents with no candidate or
        # citation chunks have no document matches to judge.
        cmap = {}
    if any(any(gold[i]['modality'] != 'document' for i in indexes) for indexes in cmap.values()):
        raise ValueError('semantic_judgment_invalid_modality')

    total_hits: set[int] = set()
    details = []
    doc_candidate_count = 0
    doc_candidate_correct = 0
    document_hits_by_id: dict[str, set[int]] = {}
    candidate_hits_by_call: list[list[set[int]]] = []
    for index, (summary, seq) in enumerate(zip(summaries, candidates)):
        call_hits: set[int] = set()
        per_candidate_hits: list[set[int]] = []
        for item in seq:
            if _is_video(item):
                positions, _, _ = ref._extract_candidate_positions({'search_result_summaries':[{'candidates':[item]}]})
                hits = {gi for gi, g in enumerate(gold) if g['modality'] == 'video' and _video_retrieval_gold_matches(positions, g)}
            elif docs:
                cid = str(item.get('chunk_id') or item.get('id') or '').strip()
                candidate_identity = _with_candidate_source(item, source_map.get(cid))
                hits = {
                    gi for gi in cmap[cid]
                    if gold[gi]['modality'] == 'document' and _retrieval_source_matches(gold[gi], candidate_identity)
                }
                if index < search_call_count:
                    doc_candidate_count += 1
                    doc_candidate_correct += bool(hits)
                    for candidate_id in (item.get('chunk_id'), item.get('id'), item.get('evidence_id')):
                        if candidate_id:
                            document_hits_by_id.setdefault(str(candidate_id), set()).update(hits)
            else:
                hits = set()
            if index < search_call_count:
                total_hits.update(hits)
            call_hits.update(hits)
            per_candidate_hits.append(hits)
        candidate_hits_by_call.append(per_candidate_hits)
        query = str(summary.get('query') or '')
        details.append({'call_index':index, 'query':query,
                        'returned_count':len(seq), 'hit_indices':sorted(call_hits)})

    # Recall@10 pools candidate chunks by same-rank round-robin across successful calls.
    # Repeated chunk entries remain separate pool positions, but each unique gold
    # evidence item contributes at most once to the numerator.
    pool_summaries = summaries[search_call_count:] if ranking_summaries is not None else summaries
    pool_candidates = candidates[search_call_count:] if ranking_summaries is not None else candidates
    pool_hits = candidate_hits_by_call[search_call_count:] if ranking_summaries is not None else candidate_hits_by_call
    pool: list[tuple[int, int]] = []
    for rank in range(max((len(seq) for seq in pool_candidates), default=0)):
        for call_index, seq in enumerate(pool_candidates):
            if rank < len(seq):
                pool.append((call_index, rank))
                if len(pool) == 10:
                    break
        if len(pool) == 10:
            break
    pool_hit_gold_indices: set[int] = set()
    gold_first_hits: dict[int, dict[str, int]] = {}
    for pool_rank, (call_index, rank) in enumerate(pool, start=1):
        hits = pool_hits[call_index][rank]
        pool_hit_gold_indices.update(hits)
        for gold_index in hits:
            gold_first_hits.setdefault(gold_index, {
                'pool_rank': pool_rank,
                'call_index': call_index,
                'call_rank': rank + 1,
            })
    pool_hit_gold_count = len(pool_hit_gold_indices)
    # One reciprocal rank per question: the first candidate that matches any
    # annotated evidence determines RR@10. Aggregate these values across questions.
    first_hit_rank = min((hit['pool_rank'] for hit in gold_first_hits.values()), default=None)
    ranking_score = 1.0 / first_hit_rank if first_hit_rank is not None else 0.0
    ranking_details = [
        {
            'gold_index': gold_index,
            'gold_modality': gold[gold_index]['modality'],
            'gold_title': gold[gold_index].get('title') or '',
            'gold_asset_id': gold[gold_index].get('asset_id') or '',
            'gold_excerpt': str(gold[gold_index].get('text') or '')[:160] or None,
            'gold_time_range': (
                {'start': gold[gold_index].get('start'), 'end': gold[gold_index].get('end')}
                if gold[gold_index]['modality'] == 'video'
                else None
            ),
            'first_pool_rank': gold_first_hits[gold_index]['pool_rank'] if gold_index in gold_first_hits else None,
            'search_call_index': gold_first_hits[gold_index]['call_index'] + 1 if gold_index in gold_first_hits else None,
            'query': (
                str(pool_summaries[gold_first_hits[gold_index]['call_index']].get('query') or '')
                if gold_index in gold_first_hits
                and gold_first_hits[gold_index]['call_index'] < len(pool_summaries)
                else None
            ),
            'call_rank': gold_first_hits[gold_index]['call_rank'] if gold_index in gold_first_hits else None,
            'reciprocal_rank': (
                1.0 / gold_first_hits[gold_index]['pool_rank']
                if gold_index in gold_first_hits else 0.0
            ),
        }
        for gold_index in range(len(gold))
    ]
    recall_at_k_denominator = len(gold)
    recall_at_k = (
        pool_hit_gold_count / recall_at_k_denominator
        if recall_at_k_denominator
        else None
    )
    doc_indices = set(range(len(docs)))
    video_indices = set(range(len(docs), len(gold)))
    document_recall_at_k_hit_count = len(pool_hit_gold_indices & doc_indices)
    video_recall_at_k_hit_count = len(pool_hit_gold_indices & video_indices)
    document_recall_at_k_denominator = len(docs)
    video_recall_at_k_denominator = len(videos)
    document_recall_at_k = (
        document_recall_at_k_hit_count / document_recall_at_k_denominator
        if document_recall_at_k_denominator
        else None
    )
    video_recall_at_k = (
        video_recall_at_k_hit_count / video_recall_at_k_denominator
        if video_recall_at_k_denominator
        else None
    )
    doc_hits = total_hits & doc_indices
    video_hits = total_hits & video_indices
    citation_hits: set[int] = set()
    correct_citations = 0
    for citation in citations:
        if citation['chunk_id'] not in cmap:
            citation_missing = True
            continue
        citation_identity = _with_candidate_source(citation, source_map.get(citation['chunk_id']))
        hits = {
            gi for gi in cmap[citation['chunk_id']]
            if gi in doc_indices and ref._asset_matches(gold[gi], citation_identity)
        }
        citation_hits.update(hits)
        correct_citations += bool(hits)
    inspect_ids, inspect_complete, _ = ref._extract_inspect_ids(metadata)
    known_ids = {str(value) for seq in candidates for item in seq for value in
                 (item.get('chunk_id'), item.get('id'), item.get('evidence_id')) if value}
    inspect_hits: set[int] = set()
    for _, _, evidence_id in inspect_ids:
        if evidence_id not in known_ids:
            inspect_complete = False
        inspect_hits.update(document_hits_by_id.get(evidence_id, set()))
    return {'status':'scored', 'gold_count':len(gold), 'hit_indices':sorted(total_hits),
            'recall':len(total_hits)/len(gold), 'recall_at_k':recall_at_k,
            'recall_at_k_hit_count':pool_hit_gold_count,
            'recall_at_k_denominator':recall_at_k_denominator,
            'recall_at_k_pool_count':len(pool),
            'ranking_score':ranking_score,
            'ranking_first_hit_rank':first_hit_rank,
            'ranking_score_pool_count':len(pool),
            'ranking_score_gold_hit_count':len(gold_first_hits),
            'ranking_score_gold_count':len(gold),
            'ranking_details':ranking_details,
            'document_recall_at_k':document_recall_at_k,
            'document_recall_at_k_hit_count':document_recall_at_k_hit_count,
            'document_recall_at_k_denominator':document_recall_at_k_denominator,
            'video_recall_at_k':video_recall_at_k,
            'video_recall_at_k_hit_count':video_recall_at_k_hit_count,
            'video_recall_at_k_denominator':video_recall_at_k_denominator,
            'calls':details,
            'document_gold_count':len(docs), 'document_gold_hits':len(doc_hits),
            'video_gold_count':len(videos), 'video_gold_hits':len(video_hits),
            'document_candidate_count':doc_candidate_count, 'document_candidate_correct':doc_candidate_correct,
            'document_inspect_gold_hits':len(inspect_hits & doc_indices) if inspect_complete else None,
            'document_citation_count':len(citations), 'document_citation_correct':correct_citations,
            'document_citation_gold_hits':len(citation_hits), 'document_citation_missing':citation_missing}
