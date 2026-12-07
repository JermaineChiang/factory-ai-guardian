"""Download original dataset from UCI; it is synthetic industrial data under CC BY 4.0."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
URL = 'https://archive.ics.uci.edu/static/public/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip'
def main():
    dest=Path(__file__).resolve().parent/'ai4i2020.csv'
    if dest.exists():
        print('Already available:',dest);return
    try:
        with urlopen(URL,timeout=40) as response: content=response.read()
        with ZipFile(BytesIO(content)) as zf:
            csv=next((n for n in zf.namelist() if n.lower().endswith('ai4i2020.csv')),None)
            if not csv:raise RuntimeError('CSV not found in UCI ZIP')
            dest.write_bytes(zf.read(csv))
        print('Saved original UCI dataset:',dest)
    except Exception as exc:
        raise SystemExit(f'Download failed: {exc}. Manually download ai4i2020.csv from https://archive.ics.uci.edu/dataset/601/ai4i and put it in data/.')
if __name__=='__main__':main()
