import os
import json
import re
import urllib.request

# =====================================================================
# 1. 配置中心 (Config-driven Source Management)
# =====================================================================
DATA_SOURCES = [
    {
        "source_type": "github_folder",  # 整批下載該資料夾內的所有支援檔案 (.rst/.md)
        "urls": [
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/cointegration_approach",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/distance_approach",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/spread_selection",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/hedge_ratios",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/trading",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/ml_approach",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/optimal_mean_reversion",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/time_series_approach",
            "https://github.com/hudson-and-thames/arbitragelab/tree/master/docs/source/codependence"
        ],
        "format": "rst",  # 下載後的內容清洗策略
        "prefix": "HnT_"  # 儲存到 data/raw 時的前綴名稱
    },
    {
        "source_type": "github_file_list",  # 下載指定的檔案列表 (.ipynb 轉 md)
        "urls": [
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture41-Integration-Cointegration-and-Stationarity.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture42-Introduction-to-Pairs-Trading.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture09-Linear-Correlation-Analysis.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture12-Linear-Regression.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture20-Hypothesis-Testing.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture23-p-Hacking-and-Multiple-Comparisons-Bias.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture43-Autocorrelation-and-AR-Models.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture27-Introduction-to-Volume-Slippage-and-Liquidity.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture28-Market-Impact-Models.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture07-Variance.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture08-Statistical-Moments.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture10-Instability-of-Estimates.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture14-Regression-Model-Instability.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture18-Residual-Analysis.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture44-ARCH-GARCH-and-GMM.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture45-Kalman-Filters.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture37-Long-Short-Equity.ipynb",
            "https://github.com/quantrocket-codeload/quant-finance-lectures/blob/master/quant_finance_lectures/Lecture40-VaR-and-CVaR.ipynb"
        ],
        "format": "ipynb",
        "prefix": "QR_"
    }
]

# =====================================================================
# 2. 格式化清洗器 (Format Parsers)
# =====================================================================

def clean_rst_to_md(text: str) -> str:
    """轉換 reStructuredText 並過濾 Sphinx 特有語法與雜訊"""
    # 1. 移除 HTML 區塊與常見標籤
    text = re.sub(r'\.\.\s+raw::\s+html\n(?:[ \t]*\n)*(?:[ \t]+.*?\n)+', '\n', text)
    text = re.sub(r'<iframe.*?>.*?</iframe>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<button.*?>.*?</button>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'</?div.*?>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'</?span.*?>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<br\s*/?>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<a href.*?>.*?</a>', '', text, flags=re.DOTALL | re.IGNORECASE)
    
    # 2. 移除 Sphinx 特定的跨檔案連結與 autodoc 指令
    text = re.sub(r'\.\.\s+_[A-Za-z0-9_-]+:[ \t]*\n', '', text)
    text = re.sub(r'\.\.\s+py:.*?\n', '', text)
    text = re.sub(r'\.\.\s+auto[a-z]+::.*?\n', '', text)
    
    # 3. RST admonitions -> Markdown Quotes
    text = re.sub(r'\.\.\s+(note|Tip|warning|Warning)::\s*\n', r'> **\1**:\n', text)
    
    # 4. python code blocks -> markdown code blocks
    text = re.sub(r'\.\.\s+code-block::.*?\n', r'```python\n', text)
    
    # 5. 移除 .. image:: / .. figure:: 等附加說明
    text = re.sub(r"^\s*\.\.\s+(doctest|figure|image|math|warning|info)::.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r'\.\.\s+(image|figure)::.*?(\n\S|\Z)', r'\2', text, flags=re.DOTALL)
    
    # 6. 移除其餘屬性標籤 :members:, :alt:, :math: 
    text = re.sub(r"^\s*:(members|alt|align|width|height|figclass|scale|math):.*$", "", text, flags=re.MULTILINE)
    
    # 7. RST 標題符號 ===== 轉換
    text = re.sub(r'^[-=~#*+]{3,}\n([^\n]+)\n[-=~#*+]{3,}', r'# \1', text, flags=re.MULTILINE)
    text = re.sub(r'^([^\n]+)\n[=]{3,}', r'# \1', text, flags=re.MULTILINE)
    text = re.sub(r'^([^\n]+)\n[#]{3,}', r'## \1', text, flags=re.MULTILINE)
    text = re.sub(r'^([^\n]+)\n[*]{3,}', r'### \1', text, flags=re.MULTILINE)
    text = re.sub(r'^([^\n]+)\n[-]{3,}', r'### \1', text, flags=re.MULTILINE)
    text = re.sub(r'^([^\n]+)\n[~]{3,}', r'#### \1', text, flags=re.MULTILINE)
    
    # 8. Sphinx inline 標記轉為 md 內嵌程式碼 ``
    text = re.sub(r':[a-zA-Z0-9_-]+:`([^`]+)`', r'`\1`', text)
    text = re.sub(r"^\s*\.\.\s+_`?.*?`?:.*$", "", text, flags=re.MULTILINE)
    
    # 9. 移除特定的無用標題區塊與內容（避免被 LLM 當成資料）
    text = re.sub(r'## Presentation Slides.*?(?=\n## |\Z)', '', text, flags=re.DOTALL)
    text = re.sub(r'## Research Article.*?(?=\n## |\Z)', '', text, flags=re.DOTALL)
    
    return text

def clean_ipynb_to_md(raw_content: str, filename: str) -> str:
    """剖析 Jupyter Notebook 的 JSON 結構，抽取出純粹的 Markdown 教學與程式碼"""
    nb_json = json.loads(raw_content)
    md_content = f"# {filename.replace('.ipynb', '').replace('-', ' ')}\n\n"
    
    for cell in nb_json.get('cells', []):
        if cell['cell_type'] == 'markdown':
            md_content += "".join(cell.get('source', [])) + "\n\n"
        elif cell['cell_type'] == 'code':
            code = "".join(cell.get('source', []))
            if code.strip():
                md_content += "```python\n" + code + "\n```\n\n"
                
    # 去除 Jupyter/QuantRocket 特有的版權或版面雜訊
    md_content = re.sub(r'<a href="https://www.quantrocket.com">.*?</a>', '', md_content, flags=re.DOTALL)
    md_content = re.sub(r'© Copyright .*?<br>', '', md_content)
    md_content = re.sub(r'Licensed under the .*?<br>', '', md_content)
    md_content = re.sub(r'<a href="https://www.quantrocket.com/disclaimer/">Disclaimer</a>', '', md_content)
    return md_content

def clean_md_to_md(text: str) -> str:
    """原本就是 Markdown，不用大動，直接返回"""
    return text


# 解析器對應表
FORMAT_PARSERS = {
    'rst': clean_rst_to_md,
    'ipynb': clean_ipynb_to_md,
    'md': clean_md_to_md
}

# =====================================================================
# 3. 核心下載引擎 (Fetcher Engine)
# =====================================================================

def fetch_data():
    save_dir = 'data/raw/'
    os.makedirs(save_dir, exist_ok=True)
    
    for source in DATA_SOURCES:
        source_type = source.get('source_type')
        urls = source.get('urls', [])
        fmt = source.get('format', 'md')
        prefix = source.get('prefix', '')
        
        parser_func = FORMAT_PARSERS.get(fmt, clean_md_to_md)
        
        for url in urls:
            if source_type == 'github_folder':
                process_github_folder(url, parser_func, prefix, save_dir)
            elif source_type == 'github_file_list':
                process_github_file(url, parser_func, prefix, save_dir)

def process_github_folder(folder_url: str, parser_func, prefix: str, save_dir: str):
    """解析 GitHub repository 的資料夾 API 並下載其中的文檔"""
    match = re.match(r'https://github\.com/([^/]+)/([^/]+)/tree/([^/]+)/(.*)', folder_url)
    if not match:
        print(f"❌ 無效的 GitHub 資料夾網址: {folder_url}")
        return
        
    owner, repo, branch, path = match.groups()
    api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={branch}"
    
    print(f"🔍 正在獲取資料夾清單: {path} ...")
    req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        res = urllib.request.urlopen(req)
        items = json.loads(res.read().decode('utf-8'))
    except Exception as e:
        print(f"❌ 獲取資料夾清單失敗: {e}")
        return
        
    for item in items:
        # 只抓目標文件 (支援 .rst, .md)
        if item['type'] == 'file' and (item['name'].endswith('.rst') or item['name'].endswith('.md')):
            download_url = item['download_url']
            print(f"⬇️ 正在下載 {item['name']}...")
            try:
                content = urllib.request.urlopen(urllib.request.Request(download_url, headers={'User-Agent': 'Mozilla/5.0'})).read().decode('utf-8')
                
                # 套用清洗邏輯
                clean_content = parser_func(content)
                
                # 存檔 (副檔名一律統整為 .md)且自動冠上前綴
                out_name = item['name'].split('.')[0] + '.md'
                out_name = f"{prefix}{out_name}"
                out_path = os.path.join(save_dir, out_name)
                
                with open(out_path, 'w', encoding='utf-8') as f:
                    f.write(clean_content)
                print(f"   ✅ 已儲存至 {out_path}")
            except Exception as e:
                print(f"   ❌ 下載 {item['name']} 失敗: {e}")

def process_github_file(file_url: str, parser_func, prefix: str, save_dir: str):
    """解析單一 GitHub 原始碼頁面並下載 (例如 Jupyter json 原始碼)"""
    filename = file_url.split('/')[-1]
    print(f"⬇️ 正在下載單一檔案 {filename}...")
    
    # GitHub User URL 轉 Raw Data URL
    raw_url = file_url.replace("https://github.com/", "https://raw.githubusercontent.com/")
    raw_url = raw_url.replace("/blob/", "/")
    
    try:
        req = urllib.request.Request(raw_url, headers={'User-Agent': 'Mozilla/5.0'})
        raw_content = urllib.request.urlopen(req).read().decode('utf-8')
        
        # 由於 ipynb 的解析可能需要原本的 filename 當作內文的 Markdown 大標題
        if parser_func.__name__ == 'clean_ipynb_to_md':
            clean_content = parser_func(raw_content, filename)
        else:
            clean_content = parser_func(raw_content)
            
        out_name = filename.split('.')[0] + '.md'
        out_name = f"{prefix}{out_name}"
        out_path = os.path.join(save_dir, out_name)
        
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(clean_content)
        print(f"   ✅ 已儲存至 {out_path}")
    except Exception as e:
        print(f"   ❌ 下載 {filename} 失敗: {e}")

if __name__ == "__main__":
    fetch_data()
