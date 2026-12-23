#!/usr/bin/env python3
"""ui-find.py UI_XML PATTERN: centre "x y" of the first node whose attributes match PATTERN (a regex), or nothing."""
import re, sys
for node in re.findall(r'<node [^>]*>', open(sys.argv[1]).read()):
    b = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', node)
    if b and re.search(sys.argv[2], node):
        print((int(b[1]) + int(b[3])) // 2, (int(b[2]) + int(b[4])) // 2)
        break
