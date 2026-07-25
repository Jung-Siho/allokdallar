
import streamlit as st
import requests
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from pykrx import stock
from datetime import datetime, timedelta
import time
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------
# 1. 페이지 및 커스텀 CSS 디자인 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Quant Visual Trading Terminal Pro",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .top-recommend-card {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 10px 20px rgba(0,0,0,0.12);
        margin-bottom: 20px;
    }
    .top-recommend-card h2 { color: #ffffff !important; margin-bottom: 8px; font-weight: 700; }
    .top-recommend-card p { color: #e0e6ed; font-size: 0.95rem; }
    .strategy-recommend-box {
        background-color: #eef6ff;
        border-left: 5px solid #2b6cb0;
        padding: 16px 20px;
        border-radius: 8px;
        margin-bottom: 20px;
    }
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. 대표 종목 사전에 등록 및 데이터 수집 Engine
# ---------------------------------------------------------
POPULAR_STOCKS = {
    "삼성전자": "005930", "SK하이닉스": "000660", "LG에너지솔루션": "373220", 
    "삼성바이오로직스": "207940", "현대차": "005380", "기아": "000270", 
    "셀트리온": "068270", "KB금융": "105560", "신한지주": "055550", 
    "NAVER": "035420", "POSCO홀딩스": "005490", "현대모비스": "012330", 
    "삼성물산": "028260", "카카오": "035720", "한국전력": "015760", 
    "삼성생명": "032830", "하나금융지주": "086790", "HD현대중공업": "329180", 
    "에코프로비엠": "247540", "에코프로": "086520", "알테오젠": "196170", 
    "HLB": "028300", "삼성전기": "009150", "NCSOFT": "036570",
    "한화에어로스페이스": "012450", "크래프톤": "259960", "카카오뱅크": "377300",
    "넥슨게임즈": "225070", "펄어비스": "263750", "넷마블": "251270"
}

def parse_int_safe(val_str):
    """문자열을 정수로 안전하게 변환"""
    try:
        cleaned = val_str.strip().replace(',', '')
        if cleaned in ['', '-', '+', 'N/A']:
            return 0
        return int(cleaned)
    except Exception:
        return 0

@st.cache_data(ttl=3600)
def get_top_universe():
    tickers = list(POPULAR_STOCKS.values())
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    
    try:
        for page in range(1, 3):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?page={page}"
            res = requests.get(url, headers=headers, timeout=3)
            soup = BeautifulSoup(res.text, 'html.parser')
            
            links = soup.select('a.tltle')
            for link in links:
                code = link['href'].split('code=')[-1]
                if code not in tickers:
                    tickers.append(code)
    except Exception:
        pass
            
    return tickers

def get_stock_data(ticker):
    ticker = str(ticker).zfill(6)
    
    try:
        name = stock.get_market_ticker_name(ticker)
        if not name or name == ticker:
            for k, v in POPULAR_STOCKS.items():
                if v == ticker:
                    name = k
                    break
            if not name or name == ticker:
                name = f"종목({ticker})"
    except Exception:
        name = f"종목({ticker})"
        
    today = datetime.now()
    start_day = today - timedelta(days=200)
    
    try:
        df = stock.get_market_ohlcv_by_date(start_day.strftime("%Y%m%d"), today.strftime("%Y%m%d"), ticker)
        if df is None or df.empty or len(df) < 30:
            return name, None, 0, 0
    except Exception:
        return name, None, 0, 0

    inst_net, frgn_net = 0, 0
    try:
        url = f"https://finance.naver.com/item/frgn.naver?code={ticker}"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        res = requests.get(url, headers=headers, timeout=2)
        soup = BeautifulSoup(res.text, 'html.parser')
        
        table = soup.find_all('table', class_='type2')
        if len(table) >= 2:
            rows = table[1].find_all('tr')
            for row in rows:
                cols = row.find_all('td')
                if len(cols) >= 9 and cols[0].text.strip() != "":
                    inst_net = parse_int_safe(cols[5].text)
                    frgn_net = parse_int_safe(cols[6].text)
                    break
    except Exception:
        pass
                
    return name, df, inst_net, frgn_net

# ---------------------------------------------------------
# 3. 퀀트 & 볼린저밴드 & 리스크 관리 Engine
# ---------------------------------------------------------
def analyze_quant_metrics(df, target_days=5, num_simulations=3000):
    df = df.copy()
    last_price = df['종가'].iloc[-1]
    returns = df['종가'].pct_change().dropna()
    log_returns = np.log(1 + returns)
    
    daily_volatility = log_returns.std() * 100
    cum_max = df['종가'].cummax()
    drawdown = (df['종가'] - cum_max) / cum_max
    mdd = drawdown.min() * 100
    
    delta = df['종가'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    
    loss_val = loss.iloc[-1] if loss.iloc[-1] != 0 else 1e-6
    rs = gain.iloc[-1] / loss_val
    rsi = 100 - (100 / (1 + rs))
    
    df['RSI'] = 100 - (100 / (1 + (gain / loss.replace(0, 1e-6))))
    df['MA20'] = df['종가'].rolling(window=20).mean()
    
    df['STD20'] = df['종가'].rolling(window=20).std()
    df['BB_Upper'] = df['MA20'] + (df['STD20'] * 2)
    df['BB_Lower'] = df['MA20'] - (df['STD20'] * 2)
    
    ma20 = df['MA20'].iloc[-1]
    
    drift = log_returns.mean() - (0.5 * log_returns.var())
    stdev = log_returns.std()
    
    Z = np.random.normal(size=(target_days, num_simulations))
    daily_returns = np.exp(drift + stdev * Z)
    price_paths = last_price * np.cumprod(daily_returns, axis=0)
    final_prices = price_paths[-1]
    
    win_prob = (final_prices > last_price).mean() * 100
    expected_price = np.mean(final_prices)
    expected_return = ((expected_price - last_price) / last_price) * 100
    lower_90 = np.percentile(final_prices, 5)
    upper_90 = np.percentile(final_prices, 95)
    
    take_profit = int(expected_price)
    stop_loss = int(lower_90) if lower_90 < last_price else int(last_price * 0.96)
    
    upside_potential = max(0, take_profit - last_price)
    downside_risk = max(1, last_price - stop_loss)
    risk_reward_ratio = round(upside_potential / downside_risk, 2)
    
    return {
        'df': df,
        'last_price': int(last_price),
        'ma20': int(ma20),
        'rsi': round(rsi, 1),
        'daily_volatility': round(daily_volatility, 1),
        'mdd': round(mdd, 1),
        'win_prob': round(win_prob, 1),
        'expected_return': round(expected_return, 1),
        'expected_price': int(expected_price),
        'take_profit': take_profit,
        'stop_loss': stop_loss,
        'risk_reward_ratio': risk_reward_ratio,
        'lower_90': int(lower_90),
        'upper_90': int(upper_90),
        'price_paths': price_paths
    }

def calculate_ai_score(frgn_net, inst_net, q):
    score = 0
    if frgn_net > 0: score += 20
    if inst_net > 0: score += 20
    
    if q['win_prob'] >= 55: score += 30
    elif q['win_prob'] >= 50: score += 20
    elif q['win_prob'] >= 45: score += 10
    
    if q['rsi'] <= 35: score += 15
    elif q['rsi'] <= 65: score += 10
    if q['last_price'] > q['ma20']: score += 15
    
    return score

# ---------------------------------------------------------
# 4. 분산 투자 4대 전략 백테스트 & 최적화 시뮬레이터
# ---------------------------------------------------------
def analyze_portfolio_strategies(results_df, top_n, target_budget):
    top_df = results_df.head(top_n).copy()
    
    score_sum = top_df['score'].sum()
    score_weights = top_df['score'] / score_sum if score_sum > 0 else np.ones(len(top_df)) / len(top_df)
    
    equal_weights = np.ones(len(top_df)) / len(top_df)
    
    inv_vol = 1.0 / top_df['volatility'].replace(0, 1e-6)
    vol_weights = inv_vol / inv_vol.sum()
    
    safe_rr = top_df['risk_reward_ratio'].apply(lambda x: max(0.01, x))
    rr_weights = safe_rr / safe_rr.sum()
    
    strategies = {
        "손익비 극대화 전략 (수익률 집중)": rr_weights,
        "AI 점수 가중 전략 (퀀트 종합)": score_weights,
        "안정형 역변동성 전략 (위험 최소화)": vol_weights,
        "균등 1/N 분산 전략 (전통적 분산)": equal_weights
    }
    
    summary = []
    detailed_tables = {}
    
    for name, weights in strategies.items():
        top_df_curr = top_df.copy()
        top_df_curr['weight'] = weights
        
        exp_return = (top_df_curr['exp_return'] * top_df_curr['weight']).sum()
        win_prob = (top_df_curr['win_prob'] * top_df_curr['weight']).sum()
        total_profit = int(target_budget * (exp_return / 100))
        
        alloc_rows = []
        for _, row in top_df_curr.iterrows():
            w = row['weight']
            cash = max(0, int(target_budget * w))
            shares = max(0, int(cash // row['price']))
            spent = shares * row['price']
            
            alloc_rows.append({
                "종목명": row['name'],
                "현재가": f"{row['price']:,}원",
                "할당비중": f"{round(w * 100, 1)}%",
                "할당금액": f"{cash:,}원",
                "추천 매수수량": f"{shares:,}주",
                "실제 투자금": f"{spent:,}원",
                "예상 수익률": f"{row['exp_return']}%",
                "목표 익절가": f"{row['take_profit']:,}원",
                "AI 손절가": f"{row['stop_loss']:,}원"
            })
            
        detailed_tables[name] = pd.DataFrame(alloc_rows)
        
        summary.append({
            "전략명": name,
            "기대 수익률": round(exp_return, 2),
            "예상 수익금": total_profit,
            "평균 승률": round(win_prob, 1)
        })
        
    summary_df = pd.DataFrame(summary).sort_values(by="기대 수익률", ascending=False)
    return summary_df, detailed_tables

# ---------------------------------------------------------
# 5. Plotly 차트 시각화
# ---------------------------------------------------------
def plot_price_and_rsi(df, stock_name, chart_type="선 차트", show_bb=False):
    fig = make_subplots(
        rows=2, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.08, 
        row_heights=[0.7, 0.3],
        subplot_titles=(f"📈 {stock_name} 주가 차트 ({chart_type})", f"📊 RSI 상대강도지수 (14일)")
    )
    
    if chart_type == "캔들스틱 차트":
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df['시가'], high=df['고가'],
            low=df['저가'], close=df['종가'],
            name='OHLC 캔들'
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df['종가'], mode='lines', name='종가', line=dict(color='#1f77b4', width=2)), row=1, col=1)
        
    fig.add_trace(go.Scatter(x=df.index, y=df['MA20'], mode='lines', name='20일선', line=dict(color='#ff7f0e', width=1.5, dash='dash')), row=1, col=1)
    
    if show_bb:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['BB_Upper'], 
            mode='lines', name='볼린저 상한', 
            line=dict(color='rgba(150, 150, 150, 0.5)', width=1, dash='dot')
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['BB_Lower'], 
            mode='lines', name='볼린저 하한', 
            fill='tonexty', fillcolor='rgba(200, 200, 200, 0.12)',
            line=dict(color='rgba(150, 150, 150, 0.5)', width=1, dash='dot')
        ), row=1, col=1)
    
    fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], mode='lines', name='RSI', line=dict(color='#2ca02c', width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", annotation_text="과매수(70)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="blue", annotation_text="과매도(30)", row=2, col=1)
    
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_yaxes(title_text="주가 (원)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    return fig

def plot_monte_carlo(price_paths, last_price, expected_price, timeframe_str, stock_name):
    fig = go.Figure()
    
    num_days, _ = price_paths.shape
    x_days = list(range(1, num_days + 1))
    
    sample_paths = price_paths[:, :60]
    for i in range(sample_paths.shape[1]):
        fig.add_trace(go.Scatter(
            x=[0] + x_days, 
            y=[last_price] + list(sample_paths[:, i]), 
            mode='lines', 
            line=dict(color='rgba(41, 128, 185, 0.1)', width=1), 
            showlegend=False
        ))
        
    mean_path = [last_price] + list(np.mean(price_paths, axis=1))
    fig.add_trace(go.Scatter(
        x=[0] + x_days, 
        y=mean_path, 
        mode='lines+markers', 
        name=f'평균 예상 경로 ({expected_price:,}원)', 
        line=dict(color='#e74c3c', width=3)
    ))
    
    fig.update_layout(
        title=f"🔮 {stock_name} 몬테카를로 미래 시뮬레이션 ({timeframe_str})",
        xaxis_title="경과 일수 (Day)",
        yaxis_title="주가 (원)",
        height=480,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    return fig

# ---------------------------------------------------------
# 6. Streamlit UI 화면 구성
# ---------------------------------------------------------
st.title("📈 AI Quant Visual Trading Terminal Pro")
st.caption("몬테카를로 시뮬레이션, 볼린저 밴드, 사용자 직접 검색 및 최적 수익 분산 시뮬레이터")

st.sidebar.markdown("### ⚙️ 투자 설정")

total_capital = st.sidebar.number_input(
    "💰 총 투자 가능 금액 (원)", 
    min_value=100000, 
    value=10000000, 
    step=500000, 
    format="%d"
)

allocation_pct = st.sidebar.slider("투자 할당 비중 (%)", 10, 100, 100, 10)

timeframe = st.sidebar.selectbox("🎯 목표 예측 기간", ["1일 후", "3일 후", "5일 후", "7일 후"], index=2)
target_days_map = {"1일 후": 1, "3일 후": 3, "5일 후": 5, "7일 후": 7}
target_days = target_days_map[timeframe]

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 종목 선택 방식")

scan_mode = st.sidebar.radio(
    "원하는 방식을 선택하세요:",
    ["✍️ 사용자 직접 선택/검색", "🤖 AI 자동 우량주 스캔"]
)

selected_tickers = []

if scan_mode == "🤖 AI 자동 우량주 스캔":
    scan_limit = st.sidebar.slider("스캔할 종목 수 (시가총액 순)", 10, 100, 30, 10)
    selected_tickers = get_top_universe()[:scan_limit]
else:
    st.sidebar.markdown("**📌 주요 인기 종목 검색/선택**")
    user_selected_names = st.sidebar.multiselect(
        "목록에서 선택하세요 (넥슨게임즈 포함):",
        options=list(POPULAR_STOCKS.keys()),
        default=["삼성전자", "SK하이닉스", "넥슨게임즈", "카카오"]
    )
    
    user_custom_input = st.sidebar.text_input(
        "➕ 기타 종목코드 직접 입력 (쉼표 구분)", 
        placeholder="예: 225070, 005930"
    )
    
    for name in user_selected_names:
        code = POPULAR_STOCKS[name]
        if code not in selected_tickers:
            selected_tickers.append(code)
            
    if user_custom_input:
        extra_codes = [c.strip() for c in user_custom_input.split(',') if c.strip()]
        for code in extra_codes:
            if code not in selected_tickers:
                selected_tickers.append(code)

if st.button("🚀 AI 분석 및 종합 터미널 스캔", type="primary", use_container_width=True):
    if not selected_tickers:
        st.warning("⚠️ 선택된 종목이 없습니다. 종목을 1개 이상 선택하거나 스캔 옵션을 지정해 주세요.")
    else:
        results = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, ticker in enumerate(selected_tickers):
            try:
                name, df_price, inst_net, frgn_net = get_stock_data(ticker)
                status_text.text(f"🔍 차트 및 리스크 데이터 수집 중 ({idx+1}/{len(selected_tickers)}): {name}")
                
                time.sleep(0.05)
                
                if df_price is None or len(df_price) < 30:
                    continue
                    
                q = analyze_quant_metrics(df_price, target_days=target_days)
                ai_score = calculate_ai_score(frgn_net, inst_net, q)
                
                results.append({
                    "ticker": ticker,
                    "name": name,
                    "score": ai_score,
                    "price": q['last_price'],
                    "win_prob": q['win_prob'],
                    "exp_return": q['expected_return'],
                    "exp_price": q['expected_price'],
                    "take_profit": q['take_profit'],
                    "stop_loss": q['stop_loss'],
                    "risk_reward_ratio": q['risk_reward_ratio'],
                    "lower_90": q['lower_90'],
                    "upper_90": q['upper_90'],
                    "mdd": q['mdd'],
                    "volatility": q['daily_volatility'],
                    "rsi": q['rsi'],
                    "df": q['df'],
                    "price_paths": q['price_paths']
                })
            except Exception:
                pass
                
            progress_bar.progress((idx + 1) / len(selected_tickers))
            
        status_text.empty()
        progress_bar.empty()
        
        if results and len(results) > 0:
            st.session_state['scan_results'] = results
        else:
            st.error("🚨 선택한 종목의 주식 데이터를 가져오는 데 실패했습니다. 종목코드를 다시 확인해 주세요.")

# --- 스캔 데이터 렌더링 ---
if 'scan_results' in st.session_state and len(st.session_state['scan_results']) > 0:
    results_list = st.session_state['scan_results']
    results_df = pd.DataFrame(results_list).sort_values(by="score", ascending=False)
    
    top = results_df.iloc[0]
    
    tab1, tab2, tab3 = st.tabs(["🏆 포트폴리오 분석 & 최적 분산추천", "📊 종목별 정밀 차트 터미널", "📋 전체 리더보드"])
    
    # ------------------ [Tab 1] 포트폴리오 분석 & 최적 분산 ------------------
    with tab1:
        st.markdown(f"""
        <div class="top-recommend-card">
            <h2>🔥 [{timeframe}] 분석 종목 중 종합 1위: {top['name']} ({top['ticker']})</h2>
            <p>수급 점수, RSI, 볼린저 밴드 위치 및 몬테카를로 확률 시뮬레이션 종합 1위 종목입니다.</p>
        </div>
        """, unsafe_allow_html=True)
        
        target_budget = int(total_capital * (allocation_pct / 100))
        
        st.markdown("### 🛡️ 분석 1위 종목 매수 및 손익 가이드")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("🎯 목표 익절가", f"{top['take_profit']:,} 원", f"+{top['exp_return']}%")
        r2.metric("🛑 AI 권장 손절가", f"{top['stop_loss']:,} 원", f"{round(((top['stop_loss'] - top['price'])/top['price'])*100, 1)}%", delta_color="inverse")
        r3.metric("⚖️ 손익비 (Risk/Reward)", f"1 : {top['risk_reward_ratio']}")
        r4.metric("📊 승률 (Win Rate)", f"{top['win_prob']}%")
        
        st.markdown("---")
        
        st.markdown("### 🧺 선택 종목 AI 스마트 분산 투자 시뮬레이터")
        st.caption("선택하신 종목들을 대상으로 4가지 자금 배분 전략 중 현재 어떤 전략이 가장 돈이 잘 벌리는지 백테스팅합니다.")
        
        max_n = len(results_df)
        
        # [수정] max_n이 1일 때 슬라이더 예외 에러 방지 처리
        if max_n <= 1:
            top_n = 1
            st.info("💡 선택된 분석 종목이 1개이므로 해당 종목에 100% 자금이 할당됩니다.")
        else:
            top_n = st.slider("분산 투자에 포함할 종목 수 선택 (상위 N개):", min_value=1, max_value=max_n, value=min(5, max_n))
        
        summary_df, detailed_tables = analyze_portfolio_strategies(results_df, top_n, target_budget)
        best_strategy = summary_df.iloc[0]
        
        st.markdown(f"""
        <div class="strategy-recommend-box">
            <h4>💡 AI 최고 수익 전략 진단 결과</h4>
            <p>선택하신 종목 조합에서는 <b>[{best_strategy['전략명']}]</b>을(를) 적용할 때 
            기대 수익률 <b>+{best_strategy['기대 수익률']}% (예상 수익금 +{best_strategy['예상 수익금']:,}원)</b>으로 자금이 가장 효율적으로 증식됩니다!</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"#### 📊 Top {top_n} 종목 4대 자금 배분 전략 비교")
        
        st.dataframe(
            summary_df.style.highlight_max(axis=0, subset=['기대 수익률', '예상 수익금', '평균 승률'], color='#d4edda'),
            use_container_width=True, 
            hide_index=True
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        selected_strat_name = st.selectbox("📋 상세 매수 수량 표를 확인할 전략을 선택하세요:", options=summary_df['전략명'].tolist())
        st.markdown(f"##### 💳 [{selected_strat_name}] 상세 종목별 매수 가이드")
        st.dataframe(detailed_tables[selected_strat_name], use_container_width=True, hide_index=True)

    # ------------------ [Tab 2] 종목별 정밀 차트 터미널 ------------------
    with tab2:
        st.markdown("### 🔍 상세 차트 및 지표 분석 종목 선택")
        
        stock_options = [f"{row['name']} ({row['ticker']}) | 점수: {row['score']}점" for _, row in results_df.iterrows()]
        selected_option = st.selectbox(
            "분석할 종목을 선택하세요:",
            options=stock_options,
            index=0
        )
        
        selected_index = stock_options.index(selected_option)
        s = results_df.iloc[selected_index]
        
        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            chart_type = st.radio("📊 차트 형태 선택:", ["선 차트", "캔들스틱 차트"], horizontal=True)
        with c_opt2:
            show_bb = st.checkbox("⚙️ 볼린저 밴드(Bollinger Bands) 표시", value=True)
            
        st.markdown(f"#### 📊 [{s['name']} ({s['ticker']})] 종합 트레이딩 터미널")
        
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("현재가", f"{s['price']:,} 원")
        m2.metric("🎯 목표 익절가", f"{s['take_profit']:,} 원")
        m3.metric("🛑 AI 손절가", f"{s['stop_loss']:,} 원")
        m4.metric("⚖️ 손익비", f"1 : {s['risk_reward_ratio']}")
        m5.metric(f"{timeframe} 상승확률", f"{s['win_prob']}%")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_c1, col_c2 = st.columns(2)
        
        with col_c1:
            fig_p = plot_price_and_rsi(s['df'], s['name'], chart_type=chart_type, show_bb=show_bb)
            st.plotly_chart(fig_p, use_container_width=True)
            
        with col_c2:
            fig_m = plot_monte_carlo(s['price_paths'], s['price'], s['exp_price'], timeframe, s['name'])
            st.plotly_chart(fig_m, use_container_width=True)

    # ------------------ [Tab 3] 전체 리더보드 ------------------
    with tab3:
        st.markdown(f"### 📋 분석 종목 전체 리더보드 (총 {len(results_df)}개)")
        
        target_budget = int(total_capital * (allocation_pct / 100))
        display_df = results_df[['name', 'score', 'price', 'win_prob', 'exp_return', 'take_profit', 'stop_loss', 'risk_reward_ratio', 'rsi']].copy()
        display_df['추천 매수 수량'] = display_df['price'].apply(lambda p: f"{max(0, int(target_budget // p)):,} 주")
        
        display_df.columns = [
            '종목명', 'AI점수', '현재가(원)', f'상승확률({timeframe})', 
            f'예상수익률({timeframe})', '목표익절가(원)', 'AI손절가(원)', '손익비', 'RSI', '단일 종목 매수 수량'
        ]
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)