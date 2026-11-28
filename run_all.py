"""Выполнить ноутбуки и сохранить их выводы."""

import argparse
from pathlib import Path
import os

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import configure_inline_support, set_matplotlib_formats
import matplotlib


ROOT = Path(__file__).resolve().parent


def execute(path):
    print(f'Выполняется {path.relative_to(ROOT)}', flush=True)
    notebook = nbformat.read(path, as_version=4)
    shell = InteractiveShell.instance()
    shell.reset(new_session=False)
    matplotlib.use('module://matplotlib_inline.backend_inline')
    configure_inline_support(shell, 'module://matplotlib_inline.backend_inline')
    set_matplotlib_formats('png')

    previous = Path.cwd()
    try:
        os.chdir(path.parent)
        cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
        for count, cell in enumerate(cells, 1):
            print(f'  Ячейка {count}/{len(cells)}', flush=True)
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=False)
            if not result.success:
                print(captured.stdout, end='')
                result.raise_error()

            outputs = []
            if captured.stdout:
                outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
            if captured.stderr:
                outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
            for output in captured.outputs:
                outputs.append(nbformat.v4.new_output('display_data', data=output.data,
                                                       metadata=output.metadata))
            cell.execution_count = count
            cell.outputs = outputs
    finally:
        os.chdir(previous)
    nbformat.write(notebook, path)
    print(f'Готово {path.relative_to(ROOT)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--lab', type=int, choices=range(1, 6), help='выполнить одну работу')
    selection.add_argument('--summary', action='store_true', help='пересчитать только сравнение')
    options = parser.parse_args()
    if not options.summary:
        candidates = sorted(ROOT.glob('lab0*/lab.ipynb'))
        if len(candidates) != 5:
            raise FileNotFoundError('Ожидалось пять лабораторных с файлом lab.ipynb.')
        for i, notebook in enumerate(candidates, 1):
            if options.lab in (None, i):
                execute(notebook)
    if options.lab is None:
        execute(ROOT / 'comparison.ipynb')


if __name__ == '__main__':
    main()
