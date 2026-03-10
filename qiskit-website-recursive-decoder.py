"""
qiskit-website-recursive-decoder.py

QRAM 互換デコーダー — qiskit-website-recursive-encoder2.py が生成した
crawled_data 構造体からページ特徴量を復元し、高速アクセス可能な QRAM スタイルの
テーブルに格納する。

【可逆性について】
encoder2 は各ページの特徴量を per-page min/max 正規化で [0, π] にマッピングして
から RY(angle) で量子回路に埋め込む。回路だけを保存すると正規化スケール
(feature_min, feature_max) が失われるため、同じ正規化パターンを持つ別のベクトル
を区別できない。encoder2 が feature_min / feature_max / angles を crawled_data に
保存するのはこのためであり、本デコーダーはその情報を利用して元の生特徴量を
正確に再構築する。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

try:
    from qiskit import QuantumCircuit
except ImportError:  # Qiskit が未インストールの環境でも基本機能を使えるようにする
    QuantumCircuit = Any  # type: ignore


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------

@dataclass
class DecodedPage:
    """1 ページ分のデコード結果を保持するデータクラス。"""
    url: str
    normalized_features: np.ndarray          # [0, 1] に正規化された特徴量
    raw_features: Optional[np.ndarray] = None  # 元の生特徴量（メタデータがある場合）
    feature_min: Optional[float] = None       # 正規化に使った最小値
    feature_max: Optional[float] = None       # 正規化に使った最大値
    angles: Optional[np.ndarray] = None       # 量子回路に埋め込んだ回転角 (rad)


# ---------------------------------------------------------------------------
# QRAM 抽象レイヤー
# ---------------------------------------------------------------------------

class SimpleQRAM:
    """
    QRAM スタイルのアドレス指定可能なメモリの古典的な実装。

    整数アドレスと URL の両方からフィーチャーベクトルを O(1) で検索できる。
    アドレスレジスタを別途準備する量子実験のバックエンドストレージとして機能する。
    """

    def __init__(self):
        self._memory: Dict[int, np.ndarray] = {}
        self._url_to_addr: Dict[str, int] = {}
        self._addr_to_url: Dict[int, str] = {}

    # --- 書き込み -----------------------------------------------------------

    def write(self, address: int, url: str, data: np.ndarray) -> None:
        """指定アドレスにフィーチャーベクトルを書き込む。"""
        self._memory[address] = np.array(data, dtype=float)
        self._url_to_addr[url] = address
        self._addr_to_url[address] = url

    # --- 読み込み -----------------------------------------------------------

    def read(self, address: int) -> np.ndarray:
        """アドレスを指定してフィーチャーベクトルを取得する（高速 O(1) ルックアップ）。"""
        return self._memory[address]

    def read_by_url(self, url: str) -> np.ndarray:
        """URL を指定してフィーチャーベクトルを取得する（高速 O(1) ルックアップ）。"""
        return self._memory[self._url_to_addr[url]]

    def url_to_address(self, url: str) -> int:
        """URL に対応するアドレスを返す。"""
        return self._url_to_addr[url]

    def address_to_url(self, address: int) -> str:
        """アドレスに対応する URL を返す。"""
        return self._addr_to_url[address]

    def __len__(self) -> int:
        return len(self._memory)

    def items(self):
        """(address, url, feature_vector) のタプルをアドレス昇順で返すイテレータ。"""
        for address in sorted(self._memory.keys()):
            yield address, self._addr_to_url[address], self._memory[address]


# ---------------------------------------------------------------------------
# デコーダー本体
# ---------------------------------------------------------------------------

class RecursiveQuantumDecoder:
    """
    qiskit-website-recursive-encoder2.py が生成した crawled_data を
    QRAM 互換テーブルにデコードするクラス。

    デコードフロー:
        1. crawled_data[url]['circuit'] から RY 角度を回収する。
           （encoder2 が 'angles' を保存している場合はそちらを優先して高速化。）
        2. 角度を [0, 1] 正規化特徴量に変換（angle / π）。
        3. feature_min / feature_max を使って生特徴量を正確に復元する。
        4. 復元したベクトルを SimpleQRAM に書き込む。
    """

    def __init__(self):
        self.qram = SimpleQRAM()
        self.decoded_pages: Dict[str, DecodedPage] = {}

    # ------------------------------------------------------------------
    # 静的ユーティリティ
    # ------------------------------------------------------------------

    @staticmethod
    def decode_angles_from_circuit(circuit) -> np.ndarray:
        """量子回路の RY ゲートから回転角を回収する。

        encoder2 が 'angles' キーを持つ場合はそちらを使う方が高速だが、
        回路のみが手元にある場合のフォールバックとして機能する。
        """
        angles: List[float] = [0.0] * circuit.num_qubits
        for instruction, qargs, _ in circuit.data:
            if instruction.name == "ry":
                angle = float(instruction.params[0])
                qubit_index = circuit.find_bit(qargs[0]).index
                angles[qubit_index] = angle
        return np.array(angles, dtype=float)

    @staticmethod
    def angles_to_normalized(angles: np.ndarray) -> np.ndarray:
        """回転角 [0, π] を正規化特徴量 [0, 1] に変換する。"""
        return np.clip(angles / np.pi, 0.0, 1.0)

    @staticmethod
    def denormalize(
        normalized: np.ndarray,
        feature_min: float,
        feature_max: float,
    ) -> np.ndarray:
        """正規化特徴量と min/max から元の生特徴量を復元する。

        encoder2 の正規化式の逆変換:
            raw = normalized * (feature_max - feature_min) + feature_min
        """
        if feature_max - feature_min == 0:
            return np.full_like(normalized, fill_value=feature_min, dtype=float)
        return normalized * (feature_max - feature_min) + feature_min

    # ------------------------------------------------------------------
    # ページ単位のデコード
    # ------------------------------------------------------------------

    def decode_page(
        self,
        url: str,
        payload: Dict[str, Any],
    ) -> DecodedPage:
        """crawled_data の 1 エントリから DecodedPage を生成する。

        payload は encoder2 が保存した辞書:
            {
                'circuit':     QuantumCircuit,
                'features':    np.ndarray,        # 生特徴量（存在する場合）
                'feature_min': float,             # 正規化メタデータ
                'feature_max': float,
                'angles':      np.ndarray,        # 事前計算済み角度（オプション）
            }
        """
        # --- 角度を取得 ---------------------------------------------------
        # encoder2 が 'angles' を保存している場合は回路解析を省略して高速化
        if 'angles' in payload:
            angles = np.array(payload['angles'], dtype=float)
        else:
            angles = self.decode_angles_from_circuit(payload['circuit'])

        normalized = self.angles_to_normalized(angles)

        # --- 生特徴量の復元 -----------------------------------------------
        # encoder2 が生特徴量を直接保存している場合はそれを使う（最も正確）
        if 'features' in payload:
            raw = np.array(payload['features'], dtype=float)
        elif 'feature_min' in payload and 'feature_max' in payload:
            raw = self.denormalize(
                normalized,
                float(payload['feature_min']),
                float(payload['feature_max']),
            )
        else:
            # メタデータなし: 正規化値のみ保持
            raw = None

        decoded = DecodedPage(
            url=url,
            normalized_features=normalized,
            raw_features=raw,
            feature_min=payload.get('feature_min'),
            feature_max=payload.get('feature_max'),
            angles=angles,
        )
        self.decoded_pages[url] = decoded
        return decoded

    # ------------------------------------------------------------------
    # QRAM への一括ロード
    # ------------------------------------------------------------------

    def load_into_qram(
        self,
        crawled_data: Dict[str, Dict[str, Any]],
        use_raw: bool = True,
    ) -> SimpleQRAM:
        """crawled_data を全件デコードして QRAM に書き込む。

        Args:
            crawled_data: encoder2 の self.crawled_data をそのまま渡す。
            use_raw:      True なら生特徴量を、False なら正規化特徴量を QRAM に格納。
                          生特徴量がない場合は正規化特徴量にフォールバックする。

        Returns:
            書き込み済みの SimpleQRAM インスタンス。
        """
        self.qram = SimpleQRAM()

        for address, (url, payload) in enumerate(crawled_data.items()):
            decoded = self.decode_page(url, payload)

            if use_raw and decoded.raw_features is not None:
                vector = decoded.raw_features
            else:
                vector = decoded.normalized_features

            self.qram.write(address, url, vector)

        return self.qram

    # ------------------------------------------------------------------
    # 高速クエリ（O(1) ルックアップ）
    # ------------------------------------------------------------------

    def query_by_url(self, url: str) -> np.ndarray:
        """URL からフィーチャーベクトルを O(1) で取得する。"""
        return self.qram.read_by_url(url)

    def query_by_address(self, address: int) -> np.ndarray:
        """整数アドレスからフィーチャーベクトルを O(1) で取得する。"""
        return self.qram.read(address)


# ---------------------------------------------------------------------------
# 表示ユーティリティ
# ---------------------------------------------------------------------------

def print_decoded_page(decoded: DecodedPage) -> None:
    """デコード結果を人間が読みやすい形式で表示する。"""
    print(f"URL: {decoded.url}")
    print(f"  feature_min        : {decoded.feature_min}")
    print(f"  feature_max        : {decoded.feature_max}")
    if decoded.angles is not None:
        print(f"  angles (rad)       : {np.round(decoded.angles, 4)}")
    print(f"  normalized_features: {np.round(decoded.normalized_features, 4)}")
    if decoded.raw_features is not None:
        f = decoded.raw_features
        print(f"  raw_features       : {np.round(f, 2)}")
        print(f"    リンク数           : {int(round(f[0]))}")
        print(f"    文字数             : {int(round(f[1]))}")
        print(f"    見出し数           : {int(round(f[2]))}")
        print(f"    画像数             : {int(round(f[3]))}")
    print()


# ---------------------------------------------------------------------------
# 動作確認用スタンドアロン実行ブロック
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import importlib.util
    import pathlib

    # encoder2 をインポートしてクロール結果を取得する
    # 使い方: python qiskit-website-recursive-decoder.py <start_url>
    if len(sys.argv) < 2:
        print("使い方: python qiskit-website-recursive-decoder.py <start_url>")
        sys.exit(1)

    start_url = sys.argv[1]

    # --- エンコーダーを実行してクロールデータを収集 ---
    try:
        from qiskit_website_recursive_encoder2 import RecursiveQuantumEncoder  # type: ignore
    except ImportError:
        # ファイル名にハイフンが含まれるため importlib で読み込む
        _spec = importlib.util.spec_from_file_location(
            "encoder2",
            pathlib.Path(__file__).parent / "qiskit-website-recursive-encoder2.py",
        )
        if _spec is None or _spec.loader is None:
            print("エラー: qiskit-website-recursive-encoder2.py が見つかりません。")
            sys.exit(1)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        RecursiveQuantumEncoder = _mod.RecursiveQuantumEncoder

    print("--- クロール & エンコード開始 ---")
    encoder = RecursiveQuantumEncoder(max_depth=1, max_links_per_page=2)
    encoder.crawl_and_encode(start_url)
    print(f"--- クロール完了: {len(encoder.crawled_data)} ページ ---\n")

    # --- QRAM へデコード & ロード ---
    decoder = RecursiveQuantumDecoder()
    qram = decoder.load_into_qram(encoder.crawled_data, use_raw=True)

    print(f"QRAM にロードされたページ数: {len(qram)}\n")

    # --- 結果の表示 ---
    for address, url, vector in qram.items():
        decoded = decoder.decoded_pages[url]
        print_decoded_page(decoded)

    # --- URL によるスポットクエリのデモ ---
    first_url = next(iter(encoder.crawled_data))
    print(f"スポットクエリ (URL): {first_url}")
    print(f"  QRAM フィーチャー: {np.round(decoder.query_by_url(first_url), 2)}\n")

    # --- アドレスによるスポットクエリのデモ ---
    print(f"スポットクエリ (address=0): {np.round(decoder.query_by_address(0), 2)}")
