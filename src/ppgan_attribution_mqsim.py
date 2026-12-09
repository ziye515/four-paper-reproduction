"""Build and run an isolated, arrival-tagged MQSim diagnostic."""

import hashlib
import re
import shutil
import subprocess

import numpy as np

from ppgan_mqsim import build_xml


def build(source, target, log):
    stamp = target / ".attribution-binary"
    if stamp.exists() and (target / "MQSim").is_file():
        return
    if not target.exists():
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git"))
    patches = {
        "host/IO_Flow_Base.cpp": [
            ("sqe->Command_Identifier = request->IO_queue_info;",
             "sqe->Reserved = request->Arrival_time;\n\t\tsqe->Command_Identifier = request->IO_queue_info;"),
            ("const uint64_t sample[] = {device_response_time, request_delay};",
             "const uint64_t sample[] = {device_response_time, request_delay, request->Arrival_time};"),
        ],
        "ssd/Data_Cache_Manager_Flash_Advanced.cpp": [
            ('#include "FTL.h"', '#include "FTL.h"\n#include <fstream>'),
            ("++measured_write_pages;",
             """++measured_write_pages;
            static std::ofstream page_log("write-pages.bin", std::ios::binary);
            const uint64_t page_record[] = {
                static_cast<Submission_Queue_Entry*>(user_request->IO_command_info)->Reserved,
                std::stoull(user_request->ID), tr->LPA,
                per_stream_cache[tr->Stream_id]->Exists(tr->Stream_id, tr->LPA),
                Simulator->Time()
            };
            page_log.write(reinterpret_cast<const char*>(page_record), sizeof(page_record));"""),
            ("if (!per_stream_cache[tr->Stream_id]->Check_free_slot_availability()) {",
             """if (!per_stream_cache[tr->Stream_id]->Check_free_slot_availability()) {
                static std::ofstream evictions("write-capacity-evictions.bin", std::ios::binary);
                const uint64_t eviction_time = Simulator->Time();
                evictions.write(reinterpret_cast<const char*>(&eviction_time), sizeof(eviction_time));"""),
            ("if (((NVM_Transaction_Flash_WR*)transaction)->DataTimeStamp >= timestamp) {",
             """if (((NVM_Transaction_Flash_WR*)transaction)->DataTimeStamp >= timestamp) {
                            static std::ofstream removals("write-flash-removals.bin", std::ios::binary);
                            const uint64_t removal_time = Simulator->Time();
                            removals.write(reinterpret_cast<const char*>(&removal_time), sizeof(removal_time));"""),
        ],
    }
    for relative, replacements in patches.items():
        path = target / "src" / relative
        code = (source / "src" / relative).read_text()
        for original, replacement in replacements:
            if code.count(original) != 1:
                raise ValueError(f"could not place diagnostic counter in {relative}: {original}")
            code = code.replace(original, replacement, 1)
        path.write_text(code)
    with log.open("wb") as stream:
        subprocess.run(["make", "-j2"], cwd=target, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
    stamp.write_text(hashlib.sha256((target / "MQSim").read_bytes()).hexdigest())


def binary_rows(path, columns):
    raw = np.fromfile(path, dtype="<u8") if path.is_file() else np.empty(0, dtype="<u8")
    return raw.reshape(-1, columns)


def replay(events, selected_start, selected_stop, sim, directory):
    time, operation, address, size = events
    order = np.argsort(time, kind="stable")
    address, size = address[order], size[order]
    ns = np.rint(time[order] * 1e9).astype(np.int64)
    data = np.column_stack((ns, np.zeros_like(ns), address // 512,
                            (size + address % 512 + 511) // 512, 1 - operation[order]))
    start, stop = round(selected_start * 1e9), round(selected_stop * 1e9)
    selected = (ns >= start) & (ns < stop)
    issued = int(selected.sum())
    if not issued:
        return dict(issued=0, state="empty")
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("write-pages.bin", "write-capacity-evictions.bin", "write-flash-removals.bin",
                 "nvme-completions.bin", "workload_scenario_1.xml"):
        (directory / name).unlink(missing_ok=True)
    np.savetxt(directory / "requests.trace", data, fmt="%d")
    build_xml(sim, directory, 100, 512)
    log_path = directory / "mqsim.log"
    try:
        with log_path.open("wb") as log:
            subprocess.run([str(sim / "MQSim"), "-i", "ssd.xml", "-w", "workload.xml"], cwd=directory,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           timeout=360, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        lines = [line for line in log_path.read_text(errors="replace").splitlines() if line.strip()]
        raise RuntimeError(f"{exc}: {' | '.join(lines[-3:])}") from exc
    completions = binary_rows(directory / "nvme-completions.bin", 3)
    completions = completions[(completions[:, 2] >= start) & (completions[:, 2] < stop)]
    all_pages = binary_rows(directory / "write-pages.bin", 5)
    pages = all_pages[(all_pages[:, 0] >= start) & (all_pages[:, 0] < stop)]
    hits, denominator = int(pages[:, 3].sum()), len(pages)
    _, request_index = np.unique(pages[:, 1], return_inverse=True)
    per_request = np.bincount(request_index, weights=pages[:, 3].astype(float))
    per_request_pages = np.bincount(request_index)
    seen = {}
    first_write = short_reuse = 0
    for arrival, _, page, _, _ in all_pages[np.argsort(all_pages[:, 0], kind="stable")]:
        previous = seen.get(page)
        if start <= arrival < stop:
            first_write += previous is None
            short_reuse += previous is not None and int(arrival) - int(previous) <= 100000
        seen[page] = arrival
    def interval_count(name):
        records = binary_rows(directory / name, 1)
        return int(((records >= start) & (records < stop)).sum())

    log_text = (directory / "mqsim.log").read_text(errors="replace")
    match = re.search(r"MEASURED_WRITE_CACHE (\d+) (\d+)", log_text)
    if not match or tuple(map(int, match.groups())) != (int(all_pages[:, 3].sum()), len(all_pages)):
        raise ValueError("Per-page event log disagrees with lifetime MQSim counters")
    xml = (directory / "workload_scenario_1.xml").read_text(errors="replace")
    cmt = re.search(r'CMT_Hits_For_Write="(\d+)"', xml)
    cmt_queries = re.search(r'Total_CMT_Queries_For_Writes="(\d+)"', xml)
    return dict(state="done", issued=issued, completed=len(completions), prefix_requests=int((ns < start).sum()),
                writes=int((operation[order][selected] == 1).sum()), pages=denominator, hits=hits,
                hit_pct=100 * hits / denominator if denominator else None,
                requests_with_write_lookups=len(per_request), any_page_hit=int((per_request > 0).sum()),
                all_pages_hit=int((per_request == per_request_pages).sum()),
                first_write_pages=first_write, short_reuse_pct=100 * short_reuse / denominator if denominator else None,
                p99_ms=float(np.quantile(completions[:, 0], .99) / 1e6) if len(completions) else None,
                capacity_evictions_in_time_interval=interval_count("write-capacity-evictions.bin"),
                flash_removals_in_time_interval=interval_count("write-flash-removals.bin"),
                cmt_hits_whole_run=int(cmt[1]) if cmt else None,
                cmt_queries_whole_run=int(cmt_queries[1]) if cmt_queries else None,
                trace_sha256=hashlib.sha256((directory / "requests.trace").read_bytes()).hexdigest(),
                simulator_sha256=(sim / ".attribution-binary").read_text())
