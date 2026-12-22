
#!/usr/bin/env python3
# encoding: utf-8

import os
import re
from tqdm import tqdm
import tabulate

## Custom color definitions
c_blue = "#0171ba"
c_green = "#78b01c"
c_yellow = "#f6ae2d"
c_red = "#f23535" 
c_purple = "#a66497"
c_grey = "#769393"
c_darkgrey = "#2a2b2e"

# Extended HEX color 50% transparent (last 80 number)
c_alpha_blue = "#0171ba4D"
c_alpha_green = "#78b01c4D"
c_alpha_yellow = "#f6ae2d4D"
c_alpha_red = "#f235354D"
c_alpha_purple = "#a664974D"
c_alpha_grey = "#7693934D"
c_alpha_darkgrey = "#2a2b2e4D"

# Some corner cases need more colors... :(
extended_color_palette = [
    "#cd5500", "#01c201", "#1621c3", "#9a00a2", "#8c564b", "#da3c98",
    "#7f7f7f", "#bcbd22", "#17becf"
]

color_palette_list = [c_blue,c_green,c_yellow,c_red,c_purple,c_grey,c_darkgrey] + extended_color_palette


class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    ERROR = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def log(*args, color=bcolors.ENDC, **kwargs):
    message = " ".join(str(arg) for arg in args)
    tqdm.write(f"{color}{message}{bcolors.ENDC}", **kwargs)


def _boldLatexHeader(table_latex):
    """Bolds the cells of the header row only: the first row after the first rule of the tabular environment."""
    lines = table_latex.split('\n')
    header_index = lines.index('\\hline') + 1
    row = lines[header_index].rstrip()
    row = row[:-2] if row.endswith('\\\\') else row
    cells = [cell.strip() for cell in re.split(r'(?<!\\)&', row)]
    lines[header_index] = ' & '.join(f"\\textbf{{{cell}}}" if cell else '' for cell in cells) + ' \\\\'
    return '\n'.join(lines)


def logTable(row_data, output_path = None, filename = "", colalign = None, screen_log = True, keep_strings = False):
    # keep_strings (True, or a list of column indices) prints already formatted values as they are; otherwise tabulate
    # parses them as numbers and drops their trailing zeros
    table_str = tabulate.tabulate(row_data, headers="firstrow", tablefmt="fancy_grid", colalign = colalign, disable_numparse = keep_strings)
    table_latex = tabulate.tabulate(row_data, headers="firstrow", tablefmt="latex", colalign = colalign, disable_numparse = keep_strings)
    
    if screen_log:
        if filename != "":
            log(f'{filename}', color=bcolors.OKCYAN)
        log(table_str)

    if output_path is not None and filename != "":
        file_name = os.path.join(output_path, filename.lower().replace(' ','_'))
        log(f"Stored data table in {file_name}")
        with open(f"{file_name}.txt", 'w') as file:
            file.write(f'{filename}\n')
            file.write(table_str)

        table_latex = _boldLatexHeader(table_latex)

        caption = f"{filename}"
        label = f"tab:{filename.lower().replace(' ','_')}"
        table_latex_with_caption = f"\\begin{{table}}[ht]\n\\centering\n\\footnotesize\n{table_latex}\n\\captionsetup{{justification=centering}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}"

        with open(f"{file_name}.tex", 'w') as file:
            file.write(table_latex_with_caption)




from types import MappingProxyType
def print_tuple(tupla, indent=0):
    if all(isinstance(item, float) for item in tupla):
        log(f"({type(tupla).__name__}) - {tupla}")
        return

    log("")
    for index, item in enumerate(tupla):
        log(f"{'    ' * indent}· [{index}]: ", end="")
        
        if isinstance(item, dict) or isinstance(item, MappingProxyType):
            log("(dict)" if isinstance(item, dict) else "(mappingproxy)")
            nested_dict = dict(item) if isinstance(item, MappingProxyType) else item
            print_dict(nested_dict, indent + 1)
        elif isinstance(item, (list, tuple)):
            log(f"({type(item).__name__})")
            print_tuple(item, indent + 1)
        else:
            log(f"({type(item).__name__}) - {item}")

def print_named_dict(name, dictionary):
    log(f"{name}:")
    print_dict(dictionary, indent=1)

def print_dict(dictionary, indent=0):
    for key, value in dictionary.items():
        log(f"{'    '*indent}· {key}: ", end="")

        if isinstance(value, dict) or isinstance(value, MappingProxyType):
            log("(dict)" if isinstance(value, dict) else "(mappingproxy)")
            nested_dict = dict(value) if isinstance(value, MappingProxyType) else value
            print_dict(nested_dict, indent + 1)
        elif isinstance(value, (list, tuple)):
            print_tuple(value, indent + 1)
        else:
            log(f"({type(value).__name__}) - {value}")

def print_dict_keys(dictionary, indent=0):
    for key, value in dictionary.items():
        log(f"{'    '*indent}· {key}: ", end="")
        if isinstance(value, dict) or isinstance(value, MappingProxyType):
            log("(dict)" if isinstance(value, dict) else "(mappingproxy)")
            nested_dict = dict(value) if isinstance(value, MappingProxyType) else value
            print_dict_keys(nested_dict, indent + 1)
        else:
            log(f"({type(value).__name__})")