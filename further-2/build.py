"""Build just this round's code, independent of the parent project."""
from pathlib import Path
import zipfile
import nbformat

root = Path(__file__).resolve().parent
nb = nbformat.read(root/"further_2_colab.ipynb",as_version=4)
nbformat.validate(nb)
for i,cell in enumerate(nb.cells):
    if cell.cell_type=="code":
        compile(cell.source,f"cell_{i}","exec")
files = [*root.glob("*.py"), root/"README.md",root/"requirements.txt",root/"prior.json",root/"further_2_colab.ipynb"]
for folder in ["aligner","vendor","tests/fixtures"]:
    files.extend(p for p in (root/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
with zipfile.ZipFile(root/"further_2.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
    for path in files:
        if path.suffix==".py":
            compile(path.read_bytes(),path.name,"exec")
        z.write(path,path.relative_to(root).as_posix())
print("Built further_2.zip",len(files),"files")
