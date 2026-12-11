import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from ragrag.usage import UsageLedger, read_usage_ledger


def write_parallel(directory, process):
    ledger = UsageLedger(directory)
    with ThreadPoolExecutor(max_workers=4) as threads:
        return list(threads.map(lambda number: ledger.record({
            "kind": "test", "status": "success", "model": "test-model",
            "sample": f"{process}/{number}", "usage": {"total_tokens": 1},
        }), range(40)))


def test_process_and_thread_writers_preserve_every_event_once(tmp_path):
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        identifiers = list(pool.map(write_parallel, [str(tmp_path)] * 2, range(2)))
    rows, audit = read_usage_ledger(tmp_path)
    assert len(rows) == len({row["event_id"] for row in rows}) == 80
    assert {row["sample"] for row in rows} == {f"{process}/{n}" for process in range(2) for n in range(40)}
    assert {row["event_id"] for row in rows} == {value for batch in identifiers for value in batch}
    assert not audit["damaged_records"] and not audit["event_conflicts"]
    assert audit["journal_events_missing_from_shared_log"] == 0


def test_journal_recovers_overwritten_global_event_and_retains_damage_receipt(tmp_path):
    ledger = UsageLedger(tmp_path)
    identifier = ledger.record({"kind": "test", "usage": {"total_tokens": 7}})
    shared = tmp_path / "runs/api-usage.jsonl"
    old = {"time": 1, "kind": "old", "usage": {"total_tokens": 3}}
    shared.write_text(json.dumps(old) + '\nstatus": "success"}\n', encoding="utf-8")
    rows, audit = read_usage_ledger(tmp_path, start_line=1, since=2)
    assert [row["event_id"] for row in rows] == [identifier]
    assert audit["journal_events_missing_from_shared_log"] == 1
    assert audit["damaged_records"][0]["line"] == 2
    assert sum(row["usage"]["total_tokens"] for row in rows) == 7
