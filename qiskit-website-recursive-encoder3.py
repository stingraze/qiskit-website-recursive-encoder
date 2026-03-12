"""Recursive quantum encoder that also captures outgoing URLs per page.

This module extends qiskit-website-recursive-encoder2.py by storing all valid
outgoing hyperlinks discovered on each crawled page under the ``outgoing_urls``
key.  The resulting JSON records have the schema::

    {
        "url": "...",
        "angles": [float, float, float, float],
        "feature_min": float,
        "feature_max": float,
        "features": [num_links, text_length, num_headers, num_images],
        "outgoing_urls": ["https://...", "https://...", ...]
    }

Because ``outgoing_urls`` contains *all* valid links found on a page (not only
the subset that were actually followed during the crawl), navigators such as
``qiskit-navigator2.py`` can build a real link graph from actual hyperlink
relationships instead of relying on heuristic approximations based on crawl
order or URL path hierarchy.

Seeds file support
------------------
When no ``start_url`` positional argument is given on the command line, the
script reads seed URLs from a seeds file (default: ``seeds.txt`` in the
current working directory, overridable via ``--seeds-file``).  Each line in
the seeds file is treated as a depth-0 starting point for the recursive crawl.
Blank lines and lines beginning with ``#`` are ignored, allowing comments.
The ``visited_urls`` set and ``max_pages`` limit are shared across all seeds so
that no URL is crawled twice and the global page cap is respected.
"""

import argparse
import json
import sys
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from qiskit import QuantumCircuit


def _is_valid_url(url):
    """HTTP/HTTPSの有効なURLかチェックする (モジュールレベルのユーティリティ)"""
    parsed = urlparse(url)
    return bool(parsed.netloc) and parsed.scheme in ["http", "https"]


class RecursiveQuantumEncoder:
    def __init__(self, max_depth=2, max_links_per_page=3, max_pages=None):
        """
        max_depth: リンクを辿る最大階層
        max_links_per_page: 1ページあたり処理するリンクの上限（テスト用）
        max_pages: クロールする総ページ数の上限（URL数ベース）
        """
        self.max_depth = max_depth
        self.max_links_per_page = max_links_per_page
        self.max_pages = max_pages

        # クローラーの「メモリ」。無限ループを防ぐための訪問済みURLセット
        self.visited_urls = set()

        # 抽出した回路と特徴量を保存する辞書
        # {url: {'features': np.ndarray, 'feature_min': float, 'feature_max': float,
        #        'angles': np.ndarray, 'circuit': QuantumCircuit,
        #        'outgoing_urls': list[str]}}
        # feature_min / feature_max を保存することで、角度 -> 正規化値 -> 元の特徴量
        # という逆変換（可逆デコード）が可能になる。回路だけでは正規化スケールが
        # 失われるため、このメタデータの保存が不可欠。
        self.crawled_data = {}

    def has_reached_page_limit(self):
        """総クロールページ数の上限に達したかを返す"""
        return self.max_pages is not None and len(self.visited_urls) >= self.max_pages

    def is_valid_url(self, url):
        """HTTP/HTTPSの有効なURLかチェックする"""
        return _is_valid_url(url)

    def extract_features(self, soup):
        """BeautifulSoupから4つの特徴量を抽出"""
        num_links = len(soup.find_all("a"))
        text_length = len(soup.get_text(strip=True))
        num_headers = len(soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]))
        num_images = len(soup.find_all("img"))
        return np.array([num_links, text_length, num_headers, num_images], dtype=float)

    def extract_outgoing_urls(self, soup, current_url):
        """ページ内の全有効アウトゴーイングURLを抽出して返す。

        各 <a href="..."> タグの href を絶対URLに変換し、フラグメント識別子
        （#以降）を除去したうえで is_valid_url() で検証する。
        重複は除去しつつ発見順を保持する。

        Args:
            soup: BeautifulSoup object of the page.
            current_url: Absolute URL of the current page (used for urljoin).

        Returns:
            list[str]: Deduplicated list of valid outgoing URLs in discovery order.
        """
        seen = set()
        outgoing = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            url = urljoin(current_url, href).split("#")[0]
            if self.is_valid_url(url) and url not in seen:
                seen.add(url)
                outgoing.append(url)
        return outgoing

    def encode_to_circuit(self, raw_features):
        """角度符号化 (Angle Encoding) による量子回路生成。

        可逆デコードのために回路とともにメタデータも返す。
        正規化に使った feature_min / feature_max がなければ元の特徴量を
        復元できないため、両方を呼び出し元で保存する必要がある。

        Returns:
            tuple: (QuantumCircuit, dict) — 回路と正規化メタデータの辞書。
                   メタデータには 'feature_min', 'feature_max', 'angles' が含まれる。
        """
        feature_min = float(np.min(raw_features))
        feature_max = float(np.max(raw_features))

        if feature_max - feature_min == 0:
            angles = np.zeros_like(raw_features)
        else:
            angles = (raw_features - feature_min) / (feature_max - feature_min) * np.pi

        qc = QuantumCircuit(len(angles))
        for i, angle in enumerate(angles):
            qc.ry(angle, i)

        metadata = {
            "feature_min": feature_min,
            "feature_max": feature_max,
            "angles": angles.copy(),
        }
        return qc, metadata

    def crawl_and_encode(self, current_url, current_depth=0):
        """再帰的にページをクロールし、量子回路にエンコードする"""
        if current_depth > self.max_depth or current_url in self.visited_urls:
            return

        if self.has_reached_page_limit():
            return

        print(f"{'  ' * current_depth}探索中 [Depth {current_depth}]: {current_url}")
        self.visited_urls.add(current_url)

        try:
            headers = {"User-Agent": "Mozilla/5.0 (RecursiveQuantumBot 1.0)"}
            response = requests.get(current_url, headers=headers, timeout=5)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser")

            features = self.extract_features(soup)
            circuit, metadata = self.encode_to_circuit(features)
            outgoing_urls = self.extract_outgoing_urls(soup, current_url)

            self.crawled_data[current_url] = {
                "features": features,
                "feature_min": metadata["feature_min"],
                "feature_max": metadata["feature_max"],
                "angles": metadata["angles"],
                "circuit": circuit,
                "outgoing_urls": outgoing_urls,
            }

            if current_depth < self.max_depth:
                links_found = 0
                for a_tag in soup.find_all("a", href=True):
                    next_url = urljoin(current_url, a_tag["href"])
                    next_url = next_url.split("#")[0]

                    if self.is_valid_url(next_url) and next_url not in self.visited_urls:
                        if self.has_reached_page_limit():
                            break
                        self.crawl_and_encode(next_url, current_depth + 1)
                        links_found += 1

                        if links_found >= self.max_links_per_page:
                            break

        except Exception as e:
            print(f"{'  ' * current_depth}エラー ({current_url}): {e}")


def print_page_results(url, data):
    """URLごとの特徴量・メタデータ・量子回路を分かりやすく表示する"""
    f = data["features"]
    circuit = data["circuit"]
    fmin = data["feature_min"]
    fmax = data["feature_max"]
    angles = data["angles"]
    outgoing_urls = data.get("outgoing_urls", [])

    print(f"URL: {url}")
    print(f"  リンク数      : {int(f[0])}")
    print(f"  文字数        : {int(f[1])}")
    print(f"  見出し数      : {int(f[2])}")
    print(f"  画像数        : {int(f[3])}")
    print(f"  feature_min   : {fmin}")
    print(f"  feature_max   : {fmax}")
    print(f"  angles (rad)  : {np.round(angles, 4)}")
    print(f"  回路の深さ    : {circuit.depth()}")
    print(f"  発信URL数     : {len(outgoing_urls)}")
    if outgoing_urls:
        preview = outgoing_urls[:5]
        print(f"  発信URL (先頭5件): {preview}")
    print("  量子回路:")
    print(circuit.draw(output="text"))
    print()


def save_encoded_records(crawled_data, json_path, indent=None):
    """クロール済みデータをデコーダ互換のJSON形式で保存する。

    indent を None にすると、よりコンパクトな JSON を出力でき、
    大きいクロール結果でもファイルサイズを抑えやすくなる。
    """

    def _serialise(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    records = []
    for url, data in crawled_data.items():
        record = {
            "url": url,
            "angles": data["angles"],
            "feature_min": data["feature_min"],
            "feature_max": data["feature_max"],
            "features": data["features"],
            "outgoing_urls": data.get("outgoing_urls", []),
        }
        records.append(record)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, default=_serialise, ensure_ascii=False, indent=indent)

    print(f"エンコード済みレコードを保存しました: {json_path} ({len(records)} 件)")


def load_seed_urls(filepath):
    """シードファイルから有効なURLのリストを読み込む。

    Args:
        filepath (str): シードファイルのパス。1行1URL形式。
                        空行および ``#`` で始まる行はスキップする。

    Returns:
        list[str]: 有効なURLのリスト。

    Warns:
        URLとして無効な行が含まれていた場合は警告を表示するが処理は継続する。
    """
    urls = []
    with open(filepath, encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if _is_valid_url(line):
                urls.append(line)
            else:
                print(f"警告: {filepath}:{lineno}: 無効なURLをスキップします: {line!r}")
    return urls


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Recursively crawl a website, encode page features into quantum circuits, and export decoder-compatible JSON with outgoing URLs."
    )
    parser.add_argument(
        "start_url",
        nargs="?",
        default=None,
        help="The initial URL to crawl. When omitted, seed URLs are read from the seeds file.",
    )
    parser.add_argument(
        "output_json",
        nargs="?",
        default="encoded_records.json",
        help="Path to the output JSON file.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Maximum crawl depth.",
    )
    parser.add_argument(
        "--max-links-per-page",
        type=int,
        default=2,
        help="Maximum number of links to follow per page.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum total number of pages/URLs to crawl across the whole run.",
    )
    parser.add_argument(
        "--json-indent",
        type=int,
        default=None,
        help="Indentation level for JSON output. Use a smaller number or omit for larger/more compact output files.",
    )
    parser.add_argument(
        "--seeds-file",
        default="seeds.txt",
        help="Path to a seeds file containing one URL per line (default: seeds.txt). Used when start_url is not provided.",
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=3,
        help="Number of crawled pages to print as a preview before saving.",
    )
    return parser


if __name__ == "__main__":
    args = build_argument_parser().parse_args()

    crawler = RecursiveQuantumEncoder(
        max_depth=args.max_depth,
        max_links_per_page=args.max_links_per_page,
        max_pages=args.max_pages,
    )

    if args.start_url is not None:
        seed_urls = [args.start_url]
    else:
        seeds_path = args.seeds_file
        try:
            seed_urls = load_seed_urls(seeds_path)
        except OSError as exc:
            print(f"エラー: シードファイルを読み込めませんでした ({seeds_path}): {exc}", file=sys.stderr)
            sys.exit(1)
        if not seed_urls:
            print(f"エラー: シードファイルに有効なURLが見つかりませんでした: {seeds_path}", file=sys.stderr)
            sys.exit(1)

    n = len(seed_urls)
    print("--- クロール開始 ---")
    for i, url in enumerate(seed_urls, start=1):
        print(f"--- シード {i}/{n}: {url} ---")
        crawler.crawl_and_encode(url)
    print("--- クロール完了 ---\n")

    print(f"エンコード完了ページ数: {len(crawler.crawled_data)}\n")

    for url, data in list(crawler.crawled_data.items())[: args.preview_count]:
        print_page_results(url, data)

    save_encoded_records(crawler.crawled_data, args.output_json, indent=args.json_indent)
