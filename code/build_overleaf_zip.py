"""Build an anonymous, source-only Overleaf archive from the active manuscript."""
import hashlib
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'acl8_overleaf_submission.zip'
DEPENDENCY = re.compile(r'\\(input|tablerows|includegraphics|bibliography|bibliographystyle)(?:\[[^\]]*\])?\{([^}]+)\}')
EXT = {'input': '.tex', 'tablerows': '.tex', 'includegraphics': '.pdf',
       'bibliography': '.bib', 'bibliographystyle': '.bst'}


def sources():
    files = set()
    pending = ['main.tex', 'acl.sty', 'acl_natbib.bst']
    while pending:
        name = pending.pop()
        if name in files:
            continue
        path = (ROOT / name).resolve()
        if (not path.is_relative_to(ROOT) or path.relative_to(ROOT).as_posix() != name
                or path.suffix not in {'.tex', '.pdf', '.bib', '.bst', '.sty'}):
            raise ValueError(f'Unexpected manuscript input: {name}')
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(name)
        if path.suffix == '.pdf':
            continue
        text = path.read_text('utf8')
        # Generic checks in the release copy; author-specific blacklist omitted.
        if any(t in text.lower() for t in ('/users/', '@gmail', '@qq.com',
                                           '@163.com', '/home/', '_fid=', ':\\users\\')):
            raise ValueError(f'Check anonymity of {name}')
        if path.suffix == '.tex':
            text = re.sub(r'(?<!\\)%.*', '', text)
            pending.extend(f'tables/qba_{key}.tex' for key in re.findall(
                r'^\\qt\{[^}]+\}\{.*\}\{(\w+)\}\s*$', text, re.MULTILINE))
            for command, dep in DEPENDENCY.findall(text):
                pending.append(dep if Path(dep).suffix else dep + EXT[command])
    return sorted(files)


def main():
    files = sources()
    with zipfile.ZipFile(DEST, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in files:
            z.write(ROOT / name, name)
        z.writestr('README.txt', 'Main file: main.tex. Compile with pdfLaTeX + BibTeX (latexmk) or XeLaTeX + BibTeX.\n')
    with zipfile.ZipFile(DEST) as z:
        if z.testzip() or sorted(z.namelist()) != sorted(files + ['README.txt']):
            raise RuntimeError('Archive validation failed')
    print(f'{DEST.name}: {len(files)} dependencies + README; SHA256 {hashlib.sha256(DEST.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
