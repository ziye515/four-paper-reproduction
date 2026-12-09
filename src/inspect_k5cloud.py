"""Summarize complete K5Cloud members available in an archive or verified prefix."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tarfile


PREFIX_ROWS = 60_000


class ArchiveParts:
    def __init__(self, sources):
        self.sources = iter(sources)
        self.stream = None
        self.hasher = hashlib.sha256()
        self.bytes_read = 0
        self.stack = ExitStack()

    def read(self, count):
        blocks = []
        while count > 0:
            if self.stream is None:
                path = next(self.sources, None)
                if path is None:
                    break
                self.stream = self.stack.enter_context(path.open("rb"))
            block = self.stream.read(count)
            if not block:
                self.stream.close()
                self.stream = None
                continue
            self.hasher.update(block)
            self.bytes_read += len(block)
            blocks.append(block)
            count -= len(block)
        return b"".join(blocks)


def contiguous_parts(prefix, directory):
    plan = json.loads((directory / "plan.json").read_text())
    start = prefix.stat().st_size
    if start != plan["prefix_bytes"]:
        raise ValueError("prefix size differs from the saved download plan")
    yield prefix
    while start < plan["expected_bytes"]:
        part = directory / f"{start:012d}.part"
        length = min(plan["chunk_bytes"], plan["expected_bytes"] - start)
        if not part.is_file() or part.stat().st_size != length:
            break
        yield part
        start += length


def inspect(paths):
    members = []
    source = ArchiveParts(paths)
    unfinished = False
    with source.stack:
        try:
            with tarfile.open(fileobj=source, mode="r|bz2") as archive:
                for member in archive:
                    if not member.isfile() or not member.name.rsplit("/", 1)[-1].isdigit():
                        continue
                    records = writes = prefix_writes = 0
                    with archive.extractfile(member) as raw:
                        for row in raw:
                            columns = row.rstrip().split(b",")
                            if len(columns) != 5 or columns[2] not in (b"R", b"W"):
                                raise ValueError(f"invalid operation or row in {member.name}")
                            records += 1
                            writes += columns[2] == b"W"
                            if records <= PREFIX_ROWS:
                                prefix_writes += columns[2] == b"W"
                    if records:
                        suffix = records - PREFIX_ROWS
                        members.append({"member": member.name, "records": records,
                                        "prefix_write_fraction": prefix_writes / min(records, PREFIX_ROWS),
                                        "suffix_write_fraction": (writes - prefix_writes) / suffix if suffix > 0 else None})
        except (tarfile.ReadError, EOFError) as error:
            if "unexpected end" not in str(error).lower() and not isinstance(error, EOFError):
                raise
            unfinished = True
    return {"archive_bytes_consumed": source.bytes_read, "archive_bytes_sha256": source.hasher.hexdigest(),
            "unread_archive_tail": unfinished, "prefix_rows": PREFIX_ROWS, "members": members}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranges", type=Path, help="Optional range directory after the supplied archive prefix")
    args = parser.parse_args()
    sources = list(contiguous_parts(args.archive, args.ranges)) if args.ranges else [args.archive]
    result = inspect(sources)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"Found {len(result['members'])} complete members in {result['archive_bytes_consumed']} bytes.")
