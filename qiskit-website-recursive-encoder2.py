import json
import requests
from bs4 import BeautifulSoup
import numpy as np
from urllib.parse import urljoin, urlparse
from qiskit import QuantumCircuit
import sys

class RecursiveQuantumEncoder:
    def __init__(self, max_depth=2, max_links_per_page=3):
        """
        max_depth: リンクを辿る最大階層
        max_links_per_page: 1ページあたり処理するリンクの上限（テスト用）
        """
        self.max_depth = max_depth
        self.max_links_per_page = max_links_per_page

        # クローラーの「メモリ」。無限ループを防ぐための訪問済みURLセット
        self.visited_urls = set()

        # 抽出した回路と特徴量を保存する辞書
        # {url: {'features': np.ndarray, 'feature_min': float, 'feature_max': float,
        #        'angles': np.ndarray, 'circuit': QuantumCircuit}}
        # feature_min / feature_max を保存することで、角度 -> 正規化値 -> 元の特徴量
        # という逆変換（可逆デコード）が可能になる。回路だけでは正規化スケールが
        # 失われるため、このメタデータの保存が不可欠。
        self.crawled_data = {}

    def is_valid_url(self, url):
        """HTTP/HTTPSの有効なURLかチェックする"""
        parsed = urlparse(url)
        return bool(parsed.netloc) and parsed.scheme in ['http', 'https']

    def extract_features(self, soup):
        """BeautifulSoupから4つの特徴量を抽出"""
        num_links = len(soup.find_all('a'))
        text_length = len(soup.get_text(strip=True))
        num_headers = len(soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']))
        num_images = len(soup.find_all('img'))
        return np.array([num_links, text_length, num_headers, num_images], dtype=float)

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
            'feature_min': feature_min,
            'feature_max': feature_max,
            'angles': angles.copy(),
        }
        return qc, metadata

    def crawl_and_encode(self, current_url, current_depth=0):
        """再帰的にページをクロールし、量子回路にエンコードする"""
        # 終了条件: 最大深さに達したか、既に訪問済みの場合はスキップ
        if current_depth > self.max_depth or current_url in self.visited_urls:
            return

        print(f"{'  ' * current_depth}探索中 [Depth {current_depth}]: {current_url}")
        self.visited_urls.add(current_url)

        try:
            headers = {'User-Agent': 'Mozilla/5.0 (RecursiveQuantumBot 1.0)'}
            response = requests.get(current_url, headers=headers, timeout=5)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            # 特徴量の抽出と量子回路へのエンコード
            features = self.extract_features(soup)
            circuit, metadata = self.encode_to_circuit(features)

            # データの保存 — feature_min / feature_max / angles を保持することで
            # デコーダが元の特徴量を正確に再構築できる（可逆性の保証）。
            # URLをキーとした辞書に保存するため、QRAM スタイルの高速ルックアップも可能。
            self.crawled_data[current_url] = {
                'features': features,
                'feature_min': metadata['feature_min'],
                'feature_max': metadata['feature_max'],
                'angles': metadata['angles'],
                'circuit': circuit,
            }

            # 最大深さに達していない場合のみ、ページ内のリンクを抽出して再帰呼び出し
            if current_depth < self.max_depth:
                links_found = 0
                for a_tag in soup.find_all('a', href=True):
                    # 相対URLを絶対URLに変換
                    next_url = urljoin(current_url, a_tag['href'])

                    # URLのフラグメント（#以降）を削除して重複を減らす
                    next_url = next_url.split('#')[0]

                    if self.is_valid_url(next_url) and next_url not in self.visited_urls:
                        self.crawl_and_encode(next_url, current_depth + 1)
                        links_found += 1

                        # 探索範囲が爆発しないように制限をかける
                        if links_found >= self.max_links_per_page:
                            break

        except Exception as e:
            print(f"{'  ' * current_depth}エラー ({current_url}): {e}")


def print_page_results(url, data):
    """URLごとの特徴量・メタデータ・量子回路を分かりやすく表示する"""
    f = data['features']
    circuit = data['circuit']
    fmin = data['feature_min']
    fmax = data['feature_max']
    angles = data['angles']

    print(f"URL: {url}")
    print(f"  リンク数      : {int(f[0])}")
    print(f"  文字数        : {int(f[1])}")
    print(f"  見出し数      : {int(f[2])}")
    print(f"  画像数        : {int(f[3])}")
    print(f"  feature_min   : {fmin}")
    print(f"  feature_max   : {fmax}")
    print(f"  angles (rad)  : {np.round(angles, 4)}")
    print(f"  回路の深さ    : {circuit.depth()}")
    print("  量子回路:")
    # テキスト形式で回路図を出力
    print(circuit.draw(output='text'))
    print()


def save_encoded_records(crawled_data, json_path):
    """クロール済みデータをデコーダ互換のJSON形式で保存する。

    出力フォーマット (qiskit-website-recursive-decoder.py が期待する形式)::

        [
          {
            "url": "https://example.com",
            "angles": [0.0, 3.14, 1.57, 0.78],
            "feature_min": 5.0,
            "feature_max": 200.0,
            "features": [5, 200, 10, 8]
          },
          ...
        ]

    QuantumCircuit オブジェクトは JSON シリアライズ不可のため除外する。
    NumPy 配列・スカラーはリスト/Python スカラーに変換して出力する。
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
        }
        records.append(record)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, default=_serialise, ensure_ascii=False, indent=2)

    print(f"エンコード済みレコードを保存しました: {json_path} ({len(records)} 件)")


# ==========================================
# 実行ブロック
# ==========================================
if __name__ == "__main__":
    #This is a test, so the modified one is to get from sys.argv[1]
    #start_url = "https://ja.wikipedia.org/wiki/%E9%87%8F%E5%AD%90%E3%82%B3%E3%83%B3%E3%83%94%E3%83%A5%E3%83%BC%E3%82%BF"
    #Get from sys.arv[1] here:
    start_url = sys.argv[1]
    # 出力JSONファイルパス。指定がなければ encoded_records.json に保存する。
    # デコーダの呼び出し: python qiskit-website-recursive-decoder.py encoded_records.json
    output_json = sys.argv[2] if len(sys.argv) > 2 else "encoded_records.json"

    # Depth 2まで、各ページ最大2リンクを辿る設定で初期化
    crawler = RecursiveQuantumEncoder(max_depth=2, max_links_per_page=2)

    print("--- クロール開始 ---")
    crawler.crawl_and_encode(start_url)
    print("--- クロール完了 ---\n")

    print(f"エンコード完了ページ数: {len(crawler.crawled_data)}\n")

    # 保存されたデータの一部を確認（特徴量・メタデータ・回路を見やすく表示）
    for url, data in list(crawler.crawled_data.items())[:3]:
        print_page_results(url, data)

    # デコーダ互換JSONファイルに保存する
    save_encoded_records(crawler.crawled_data, output_json)
