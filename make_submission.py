"""The Phase 2 archive: prediction.json (byte for byte from the archive of predict_system.py), technical_report.pdf and github_url.txt at the root.
  python make_submission.py <archive of predict_system.py> <technical_report.pdf> <address of the repository> <testp2.json> <new .zip>"""
import hashlib, re, sys, zipfile
from pathlib import Path
from make_zip import NAME, validate


def main(src, pdf, url, test, dst):
    checks = validate(src, test)  # every id once and in order, integer labels 0/1/2, no other keys
    with zipfile.ZipFile(src) as z:
        prediction = z.read(NAME)
    report = Path(pdf).read_bytes()
    assert report[:5] == b'%PDF-' and re.fullmatch(r'https://github\.com/[\w.-]+/[\w.-]+', url) and not Path(dst).exists()
    files = {NAME: prediction, 'technical_report.pdf': report, 'github_url.txt': url.encode()}
    with zipfile.ZipFile(dst, 'w') as z:
        for name, body in files.items():
            e = zipfile.ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            e.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(e, body)
    with zipfile.ZipFile(dst) as z:
        assert z.namelist() == list(files) and z.testzip() is None and all(z.read(n) == b for n, b in files.items())
    print(checks['records'], 'records |', ' | '.join(f'{n} {hashlib.sha256(b).hexdigest()}' for n, b in files.items()))
    print(dst, hashlib.sha256(Path(dst).read_bytes()).hexdigest())


if __name__ == '__main__':
    main(*sys.argv[1:6])
