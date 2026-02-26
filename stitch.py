import re
import argparse
import sys

def stitch_html(base_html: str, replacement_html: str) -> str:
    """
    Finds the div with id="tab-audio" and replaces the specific 
    {{audio-analysis-placeholder}} inside it with the replacement_html.
    """
    # Regex Explanation:
    # 1. (<div[^>]*id="tab-audio"[^>]*>) 
    #    Finds the opening div tag that contains id="tab-audio".
    # 2. ([\s\S]*?)
    #    Non-greedily matches any whitespace/newlines between the tag and placeholder.
    # 3. (\{\{audio-analysis-placeholder\}\})
    #    Target capture group: the literal placeholder string.
    
    pattern = r'(<div[^>]*id="tab-audio"[^>]*>[\s\S]*?)(\{\{audio-analysis-placeholder\}\})'
    
    # We substitute using a lambda or function to ensure we keep the context (Group 1)
    # and only replace the placeholder (Group 2).
    stitched_html = re.sub(
        pattern, 
        lambda match: match.group(1) + replacement_html, 
        base_html, 
        count=1
    )
    
    return stitched_html

def main():
    parser = argparse.ArgumentParser(
        description="Inject HTML content into a placeholder within the 'tab-audio' div."
    )
    parser.add_argument("base_file", help="Path to the base HTML file.")
    parser.add_argument("content_file", help="Path to the HTML file to inject.")
    parser.add_argument("-o", "--output", help="Optional path to save the output file.")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, help="Overwrite the base file with the combined contents.")

    args = parser.parse_args()

    # Load the file contents
    with open(args.base_file, 'r', encoding='utf-8') as f:
        base_content = f.read()

    with open(args.content_file, 'r', encoding='utf-8') as f:
        replacement_content = f.read()

    # Perform the stitch
    result = stitch_html(base_content, replacement_content)

    # Handle output
    if args.output or args.overwrite:
        # either args.output is None which implies args.overwrite was true in `if` or args.output is not None
        of = args.output or args.base_file
        with open(of, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"Successfully stitched to: {of}")
    else:
        print(result)


if __name__ == "__main__":
    main()