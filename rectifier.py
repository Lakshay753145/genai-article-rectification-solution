import json
import os
import sys
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Run from any working directory, and never crash on consoles that cannot print unicode.
os.chdir(Path(__file__).resolve().parent)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from rectification_system import run, clean_article

WORKERS = int(os.getenv("RECTIFIER_WORKERS", "6"))

def get_article_mapping(article_id: str):
    # Load article mapping to get file paths
    with open('article_mapping.json', 'r') as f:
        articles = json.load(f)
    
    # Find the article by ID
    article_data = next((a for a in articles if a['article_id'] == article_id), None)
    if not article_data:
        raise ValueError(f"Article {article_id} not found in mapping")
    
    return article_data

def get_ai_generated_article(article_id: str):
    # Read the AI-generated article
    _mapping = get_article_mapping(article_id)
    fpath = _mapping['ai_generated_file']
    with open(fpath, 'r', encoding='utf-8') as f:
        article = f.read()
    return article

def get_source_article(article_id: str):
    # Read the ground-truth source article used to generate the AI article
    _mapping = get_article_mapping(article_id)
    fpath = _mapping.get('source_file')
    if not fpath or not Path(fpath).exists():
        return None
    with open(fpath, 'r', encoding='utf-8') as f:
        return f.read()

def save_rectified_article(article_id: str, rectified_content: str):
    mapping = get_article_mapping(article_id)
    fpath = mapping['rectified_file']
    
    # Ensure output directory exists
    output_path = Path(fpath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(fpath, 'w', encoding='utf-8') as f:
        f.write(rectified_content)

def rectify_article(article_id: str):
    """
    Rectify an AI-generated article.
    
    Args:
        article_id: ID of the article (e.g., 'article_001')
    
    Returns:
        str: The rectified article content
    """
    
    ai_generated_content = get_ai_generated_article(article_id)
    source_content = get_source_article(article_id)
    
    # PLUG YOUR CUSTOM RECTIFIER HERE
    try:
        rectified_content = run(ai_generated_content, source_content, article_id=article_id)
    except Exception as e:
        # Safety net: never lose an article; ship the cleaned AI text instead.
        print(f"✗ Rectifier error on {article_id}: {e} (saving cleaned article)")
        rectified_content = clean_article(ai_generated_content)
    ###################################
    
    save_rectified_article(article_id, rectified_content)
    
    print(f"✓ Rectified {article_id}")
    return rectified_content


def _process_batch(articles):
    """Rectify a list of mapping entries in parallel; one failure never stops the batch."""
    total = len(articles)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool:
        futures = {pool.submit(rectify_article, a['article_id']): a['article_id'] for a in articles}
        for fut in as_completed(futures):
            article_id = futures[fut]
            done += 1
            try:
                fut.result()
            except Exception as e:
                print(f"✗ Error processing {article_id}: {str(e)}")
                try:
                    # last resort: still write a file for this article
                    save_rectified_article(article_id, clean_article(get_ai_generated_article(article_id)))
                except Exception as e2:
                    print(f"✗ Could not save fallback for {article_id}: {e2}")
            print(f"[{done}/{total}] finished {article_id}")


def test_rectifier(count: int):
    """
    Test the rectification system on a subset of articles.
    
    Args:
        count: Number of articles to test (default: 16)
    """
    with open('article_mapping.json', 'r') as f:
        articles = json.load(f)
    _process_batch(articles[:count])


def rectify_all():
    """
    Generate rectified articles for all 104 articles.
    """
    with open('article_mapping.json', 'r') as f:
        articles = json.load(f)
    
    total = len(articles)
    _process_batch(articles)
    
    written = sum(1 for a in articles if Path(a['rectified_file']).exists())
    print(f"\n{'='*50}")
    print(f"Completed! Processed {total} articles ({written} files present in rectified_articles/).")
    print(f"{'='*50}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rectify AI-generated articles by fixing errors and inaccuracies."
    )
    parser.add_argument(
        'command',
        choices=['test', 'rectify-all'],
        help='Command to execute: "test" to process first 16 articles, "rectify-all" to process all 104 articles'
    )
    parser.add_argument(
        '--count',
        type=int,
        default=16,
        help='Number of articles to test (only applicable for "test" command, default: 16)'
    )
    
    args = parser.parse_args()
    
    if args.command == 'test':
        print(f"Testing rectification system on first {args.count} articles...")
        test_rectifier(count=args.count)
    elif args.command == 'rectify-all':
        print("Processing all articles...")
        rectify_all()