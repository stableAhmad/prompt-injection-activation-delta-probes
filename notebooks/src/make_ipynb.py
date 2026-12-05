"""Turn the '# %%' scripts in this folder into .ipynb notebooks in the parent folder.
Run: python make_ipynb.py   (needs nbformat)"""
import os, re, nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)

for name in ["01_extract_activations.py", "02_train_probes.py", "03_leave_one_style_out.py", "04_neutral_only.py"]:
    src = open(os.path.join(HERE, name), encoding="utf-8").read()
    cells = []
    for block in re.split(r"^# %%", src, flags=re.M)[1:]:
        if block.startswith(" [markdown]"):
            lines = block.split("\n")[1:]
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines).strip()
            cells.append(nbformat.v4.new_markdown_cell(md))
        else:
            cells.append(nbformat.v4.new_code_cell(block.split("\n", 1)[1].strip("\n")))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "accelerator": "GPU" if name.startswith(("01", "04")) else "None",
        "colab": {"provenance": [], **({"gpuType": "T4"} if name.startswith(("01", "04")) else {})},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}})
    path = os.path.join(OUT, name.replace(".py", ".ipynb"))
    nbformat.write(nb, path)
    print("wrote", path, len(cells), "cells")
