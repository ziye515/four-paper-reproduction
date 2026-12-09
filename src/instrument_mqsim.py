"""Add measurement-only instrumentation to the pinned MQSim source tree."""
import argparse
from pathlib import Path
import subprocess

COMMIT = "51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16"


def edit(path, anchor, replacement):
    source = path.read_text()
    if replacement in source:
        return
    if source.count(anchor) != 1:
        raise ValueError(f"unexpected source anchor in {path}")
    path.write_text(source.replace(anchor, replacement))


def instrument(root):
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"expected MQSim {COMMIT}, got {commit}")
    flow = root / "src/host/IO_Flow_Base.cpp"
    edit(flow, '#include "IO_Flow_Base.h"', '#include "IO_Flow_Base.h"\n#include <cstdint>\n#include <fstream>')
    anchor = ("\t\tsim_time_type request_delay = Simulator->Time() - request->Arrival_time;\n"
              "\t\tSTAT_serviced_request_count++;")
    edit(flow, anchor,
         "\t\tsim_time_type request_delay = Simulator->Time() - request->Arrival_time;\n"
         '\t\tstatic std::ofstream latency("nvme-completions.bin", std::ios::binary);\n'
         "\t\tconst uint64_t sample[] = {device_response_time, request_delay};\n"
         "\t\tlatency.write(reinterpret_cast<const char*>(sample), sizeof(sample));\n"
         "\t\tSTAT_serviced_request_count++;")
    cache = root / "src/ssd/Data_Cache_Manager_Flash_Advanced.cpp"
    edit(cache, "#include <stdexcept>", "#include <stdexcept>\n#include <cstdint>\n#include <iostream>")
    edit(cache, "namespace SSD_Components\n{", "namespace SSD_Components\n{\n"
         "\tstatic uint64_t measured_write_pages = 0;\n\tstatic uint64_t measured_write_hits = 0;")
    anchor = ("\t\t\t//If the logical address already exists in the cache\n"
              "\t\t\tif (per_stream_cache[tr->Stream_id]->Exists(tr->Stream_id, tr->LPA)) {\n")
    edit(cache, anchor, "\t\t\t++measured_write_pages;\n"
         + anchor + "\t\t\t\t++measured_write_hits;\n")
    anchor = "\tData_Cache_Manager_Flash_Advanced::~Data_Cache_Manager_Flash_Advanced()\n\t{\n"
    edit(cache, anchor, anchor + '\t\tstd::cout << "MEASURED_WRITE_CACHE " << measured_write_hits\n'
         "\t\t          << ' ' << measured_write_pages << std::endl;\n")
    ftl = root / "src/ssd/FTL.cpp"
    anchor = "\t\t\t\t//Step 1-4: If both read and write LPAs are not enough for preconditioning flash storage space"
    edit(ftl, anchor, "\t\t\t\t// Use the distribution inferred from this trace in Step 2.\n"
         "\t\t\t\tdecision_dist_type = stat->Address_distribution_type;\n" + anchor)


def instrument_cache_removals(root):
    cache = root / "src/ssd/Data_Cache_Manager_Flash_Advanced.cpp"
    anchor = "\tstatic uint64_t measured_write_hits = 0;"
    edit(cache, anchor, anchor + "\n\tstatic uint64_t measured_capacity_evictions = 0;"
         "\n\tstatic uint64_t measured_flash_removals = 0;")
    anchor = "\t\t          << ' ' << measured_write_pages << std::endl;\n"
    edit(cache, anchor, anchor + '\t\tstd::cout << "MEASURED_WRITE_CACHE_REMOVALS " << measured_capacity_evictions\n'
         "\t\t          << ' ' << measured_flash_removals << std::endl;\n")
    anchor = "\t\t\t\t\tData_Cache_Slot_Type evicted_slot = per_stream_cache[tr->Stream_id]->Evict_one_slot_lru();"
    edit(cache, anchor, "\t\t\t\t\t++measured_capacity_evictions;\n" + anchor)
    anchor = ("\t\t\t\t\t\t\t((Data_Cache_Manager_Flash_Advanced*)_my_instance)"
              "->per_stream_cache[transaction->Stream_id]->Remove_slot("
              "transaction->Stream_id, ((NVM_Transaction_Flash_WR*)transaction)->LPA);")
    edit(cache, anchor, "\t\t\t\t\t\t\t++measured_flash_removals;\n" + anchor)


def instrument_request_hits(root):
    request = root / "src/ssd/User_Request.h"
    anchor = "\t\tunsigned int Sectors_serviced_from_cache;"
    edit(request, anchor, anchor + "\n\t\tunsigned int measured_write_lookups = 0;"
         "\n\t\tunsigned int measured_write_hits = 0;")
    cache = root / "src/ssd/Data_Cache_Manager_Flash_Advanced.cpp"
    anchor = "\tstatic uint64_t measured_write_hits = 0;"
    edit(cache, anchor, anchor + "\n\tstatic uint64_t measured_write_requests = 0;"
         "\n\tstatic uint64_t measured_any_hit = 0;\n\tstatic uint64_t measured_all_hit = 0;")
    anchor = "\t\t          << ' ' << measured_write_pages << std::endl;\n"
    edit(cache, anchor, anchor + '\t\tstd::cout << "MEASURED_WRITE_REQUESTS " << measured_write_requests\n'
         "\t\t          << ' ' << measured_any_hit << ' ' << measured_all_hit << std::endl;\n")
    anchor = "\t\t\t++measured_write_pages;\n"
    edit(cache, anchor, anchor + "\t\t\t++user_request->measured_write_lookups;\n")
    anchor = "\t\t\t\t++measured_write_hits;\n"
    edit(cache, anchor, anchor + "\t\t\t\t++user_request->measured_write_hits;\n")
    anchor = "\t\tuser_request->Sectors_serviced_from_cache += dram_write_size_in_sectors;"
    edit(cache, anchor, "\t\tif (dram_write_size_in_sectors && user_request->Transaction_list.empty()) {\n"
         "\t\t\t++measured_write_requests;\n"
         "\t\t\tmeasured_any_hit += user_request->measured_write_hits > 0;\n"
         "\t\t\tmeasured_all_hit += user_request->measured_write_hits == user_request->measured_write_lookups;\n"
         "\t\t}\n" + anchor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache-removals", action="store_true")
    parser.add_argument("--request-hits", action="store_true")
    args = parser.parse_args()
    instrument(args.root)
    if args.cache_removals:
        instrument_cache_removals(args.root)
    if args.request_hits:
        instrument_request_hits(args.root)
