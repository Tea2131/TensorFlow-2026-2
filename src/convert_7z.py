"""
7z 압축 파일을 '전체 해제 없이' 한 번만 읽으면서 .json.gz 로 변환한다.

  python convert_7z.py "D:/matchdata7.7z" --out "D:/matchdata_gz"

- 7z 안의 파일 하나가 풀리는 대로 바로 gzip 으로 다시 압축해 저장 → 70GB 를 디스크에 풀지 않음
  (결과 약 4GB, 메모리는 버퍼 몇 MB 수준)
- 폴더 구조는 그대로 유지. match_*/timeline_*.json 은 .json.gz 로, 그 외 .txt/.json 은 원본 그대로 저장
- 중간에 끊겨도 다시 실행하면 이미 끝난 파일은 건너뛴다 (단, 7z 는 처음부터 다시 읽음)
변환 후: python count_matches.py --raw-dir "D:/matchdata_gz"
필요: pip install py7zr
"""
import argparse, gzip, os, sys, threading, time

try:
    import py7zr
    from py7zr.io import Py7zIO, WriterFactory
except ImportError:
    sys.exit("py7zr 가 필요합니다: pip install py7zr")

from features import NAME_RE

SEVENZ_MAGIC = b"7z\xbc\xaf\x27\x1c"


class GzWriter(Py7zIO):
    """py7zr 가 넘겨주는 조각(bytes)을 바로 gzip 파일에 쓴다. 파일 전체를 메모리에 올리지 않는다."""

    def __init__(self, path, compress, on_closed=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.on_closed = on_closed
        self.final, self.tmp = path, path + ".part"
        self.f = gzip.open(self.tmp, "wb", compresslevel=6) if compress else open(self.tmp, "wb")
        self.n = 0
        self.closed = False
        self._lock = threading.Lock()

    def write(self, s):
        self.f.write(s); self.n += len(s)
        return len(s)

    def read(self, size=None):
        return b""

    def seek(self, offset, whence=0):
        return self.n

    def flush(self):
        pass

    def size(self):
        return self.n

    def close(self):
        with self._lock:                          # py7zr 와 Factory 가 동시에 닫아도 한 번만
            if not self.closed:
                self.f.close()
                os.replace(self.tmp, self.final)  # 완성된 파일만 최종 이름으로
                self.closed = True
                if self.on_closed:
                    self.on_closed(self)


class Skip(Py7zIO):
    """필요 없는 파일이나 이미 변환된 파일: 풀리는 데이터를 버린다."""
    def write(self, s): return len(s)
    def read(self, size=None): return b""
    def seek(self, offset, whence=0): return 0
    def flush(self): pass
    def size(self): return 0


class Factory(WriterFactory):
    """py7zr 1.x 는 압축 블록을 여러 스레드에서 동시에 풀기 때문에 create() 가 동시에 불린다.
    그래서 '직전 파일'은 스레드별로 따로 기억하고, 집계는 잠금(lock) 안에서 한다."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.local = threading.local()
        self.lock = threading.Lock()
        self.writers = []
        self.n_done = self.n_skip = self.bytes_in = 0
        self.t0 = time.time()

    def _finish(self, w):
        if isinstance(w, GzWriter):
            w.close()                               # 구버전 py7zr 는 close 를 부르지 않으므로 보조

    def on_closed(self, w):
        """GzWriter 가 실제로 닫힐 때 한 번 불린다 (py7zr 가 닫든 Factory 가 닫든)."""
        with self.lock:
            self.n_done += 1
            self.bytes_in += w.n
            if self.n_done % 50 == 0:
                gb = self.bytes_in / 1e9
                print(f"  {self.n_done}개 변환, 원본 {gb:.1f}GB 처리, "
                      f"{gb / max(time.time() - self.t0, 1) * 60:.1f}GB/분", flush=True)

    def _finish_prev(self):
        self._finish(getattr(self.local, "prev", None))
        self.local.prev = None

    def finish_all(self):
        for w in list(self.writers):
            self._finish(w)

    def create(self, filename):
        # 여기서 '직전 파일'을 닫지 않는다. py7zr 가 다 쓴 파일을 스스로 닫으며,
        # 미리 닫으면 다른 스레드가 아직 쓰는 파일이 잘린 채 완성될 수 있다.
        # 닫히지 않은 파일은 마지막에 finish_all() 이 정리한다.
        base = os.path.basename(filename)
        rel = filename.replace("\\", "/")
        if NAME_RE.match(base) and base.endswith(".json"):
            target, compress = os.path.join(self.out_dir, rel + ".gz"), True
        elif base.lower().endswith((".txt", ".json", ".csv")):
            target, compress = os.path.join(self.out_dir, rel), False
        else:
            self.local.prev = Skip(); return self.local.prev
        if os.path.exists(target):                  # 재실행 시 이미 끝난 파일
            with self.lock:
                self.n_skip += 1
            self.local.prev = Skip(); return self.local.prev
        w = GzWriter(target, compress, on_closed=self.on_closed)
        with self.lock:
            self.writers.append(w)
        self.local.prev = w
        return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", help="7z 파일 경로")
    ap.add_argument("--out", required=True, help="변환 결과 폴더 (약 4GB 필요)")
    a = ap.parse_args()
    with open(a.archive, "rb") as f:
        if f.read(6) != SEVENZ_MAGIC:
            sys.exit(f"{a.archive} 는 7z 형식이 아닙니다. 파일 이름(확장자)을 알려주세요.")
    with py7zr.SevenZipFile(a.archive, "r") as z:
        names = [n for n in z.getnames() if NAME_RE.match(os.path.basename(n))]
        print(f"7z 안의 match/timeline 파일: {len(names)}개 → {os.path.abspath(a.out)}")
        fac = Factory(a.out)
        z.extractall(factory=fac)       # 처음부터 끝까지 한 번만 읽음
        fac.finish_all()
    print(f"완료: {fac.n_done}개 변환, {fac.n_skip}개는 이미 있어 건너뜀, "
          f"{(time.time() - fac.t0) / 60:.1f}분")
    for root, _, files in os.walk(a.out):
        for fn in files:
            if fn.endswith(".part"):
                print(f"[warn] 미완성 파일: {os.path.join(root, fn)} (다시 실행하세요)")


if __name__ == "__main__":
    main()
