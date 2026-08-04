import os
import re
from pathlib import Path

def format_markdown(content):
    # Remove standalone page numbers like \n10\n or \n 10 \n
    content = re.sub(r'\n\s*\d+\s*\n', '\n\n', content)
    
    # Split by double newline (paragraphs)
    blocks = re.split(r'\n\s*\n', content)
    
    formatted_blocks = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
            
        # If the block is a markdown table, don't touch it
        if '|' in block and '---' in block:
            formatted_blocks.append(block)
            continue
            
        # If it's a heading, leave it
        if block.startswith('#'):
            formatted_blocks.append(block)
            continue
            
        # Otherwise, replace single newlines with spaces
        # But be careful with lists (lines starting with -, *, or \d+.)
        lines = block.split('\n')
        new_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # If line is part of a list or table, we probably shouldn't blindly join
            # But wait, PDF extraction usually breaks lines randomly. 
            # If we just join them into one long string per block, it becomes a single paragraph.
            # Let's join them with a space, but if it looks like a list item, keep it on a new line?
            # Actually, if it's in a single block (separated by \n\n), it's meant to be one paragraph.
            if re.match(r'^[\-\*]\s', line) or re.match(r'^\d+\.\s', line) or line.startswith('#'):
                # Add a newline before list item if not the first line
                if new_lines:
                    new_lines.append('\n' + line)
                else:
                    new_lines.append(line)
            else:
                if new_lines and not new_lines[-1].endswith('\n'):
                    new_lines[-1] += ' ' + line
                else:
                    new_lines.append(line)
                    
        formatted_blocks.append("".join(new_lines))
        
    return '\n\n'.join(formatted_blocks)

folder = Path(r"d:\VinUni\LABS\K3-DAY08-RAG-Pipeline-TeamBalerion\data\standardized\legal")
for file in folder.glob("*.md"):
    print(f"Formatting {file.name}...")
    content = file.read_text(encoding="utf-8")
    new_content = format_markdown(content)
    file.write_text(new_content, encoding="utf-8")
    print(f"Done {file.name}")
