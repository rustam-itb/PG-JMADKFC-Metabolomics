"""Validate every file listed in the release SHA-256 manifest, cross-platform."""
import hashlib
from pathlib import Path
R = Path(__file__).resolve().parents[1]
def main():
    count = 0
    failures = []
    for line in (R / 'SHA256SUMS_RELEASE.txt').read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split('  ', 1)
        path = R / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(relative)
        count += 1
    if failures:
        print('FAILED:', *failures, sep='\n')
        return 1
    print(f'PASS: {count} files match their release SHA-256 digests.')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
