import streamlit as st
import pandas as pd
import requests
import random
from datetime import datetime
from textblob import TextBlob
from bs4 import BeautifulSoup
from transformers import pipeline
import plotly.express as px
import time
import os
import logging
from typing import List, Dict, Tuple, Optional

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 配置页面设置（应放在所有Streamlit命令之前）
st.set_page_config(
    page_title="特朗普中国言论监测仪表盘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================
# 常量定义
# ======================
REFRESH_INTERVAL = 5 * 60  # 5分钟刷新间隔（秒）
SENTIMENT_THRESHOLD = 0.1  # 情绪判断阈值
POSTS_CACHE_KEY = "truth_posts"  # 缓存键名
REFRESH_TIME_KEY = "last_refresh_time"  # 上次刷新时间键名
DATA_FILE = "trump_china_sentiment_data.csv"  # 数据保存文件

# ======================
# 模型加载与管理
# ======================
@st.cache_resource
def load_huggingface_models():
    """加载Hugging Face模型（仅在需要时加载）"""
    try:
        logger.info("开始加载Hugging Face模型...")
        # 使用轻量级模型替代，提高加载速度
        summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", revision="a4f8f3e")
        sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        logger.info("Hugging Face模型加载成功")
        return summarizer, sentiment_analyzer
    except Exception as e:
        logger.error(f"加载Hugging Face模型失败: {e}")
        st.error(f"加载Hugging Face模型失败: {e}")
        return None, None

@st.cache_data
def analyze_sentiment_cached(text: str, model_choice: str, sentiment_analyzer=None) -> Tuple[str, float]:
    """缓存情绪分析结果，避免重复计算"""
    if model_choice == "huggingface" and sentiment_analyzer:
        return analyze_sentiment_huggingface(text, sentiment_analyzer)
    else:
        return analyze_sentiment_textblob(text)

@st.cache_data
def generate_summary_cached(text: str, summarizer) -> str:
    """缓存摘要生成结果，避免重复计算"""
    return generate_summary(text, summarizer)

# ======================
# 数据获取函数
# ======================
def fetch_mock_posts() -> List[Dict]:
    """获取模拟特朗普Truth平台的帖子"""
    mock_posts = [
        {"id": 1, "text": "China is manipulating trade again! Not fair!", "timestamp": datetime.now()},
        {"id": 2, "text": "Great meeting with American farmers today! China needs to step up!", "timestamp": datetime.now()},
        {"id": 3, "text": "China’s economy is collapsing, terrible leadership!", "timestamp": datetime.now()},
        {"id": 4, "text": "We will bring manufacturing back from China!", "timestamp": datetime.now()},
        {"id": 5, "text": "Stock market doing great! America first, China second!", "timestamp": datetime.now()},
        {"id": 6, "text": "China has shown some cooperation, that’s a good sign.", "timestamp": datetime.now()},
        {"id": 7, "text": "Our trade deal with China is working well for both countries.", "timestamp": datetime.now()},
        {"id": 8, "text": "China must respect our intellectual property rights immediately!", "timestamp": datetime.now()},
    ]
    random.shuffle(mock_posts)
    return mock_posts[:random.randint(3, 6)]


def fetch_real_news(keyword="Trump China", limit=10) -> List[Dict]:
    """从Google News抓取包含特朗普+China的相关新闻"""
    try:
        logger.info(f"开始从Google News抓取新闻，关键词: {keyword}，限制: {limit}")
        url = f"https://news.google.com/rss/search?q={keyword}&hl=en-US&gl=US&ceid=US:en"
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, "xml")
        items = soup.find_all("item")
        
        news_list = []
        for i, item in enumerate(items[:limit]):
            try:
                title = item.title.text if item.title else ""
                desc = item.description.text if item.description else ""
                pub_date = item.pubDate.text if item.pubDate else ""
                link = item.link.text if item.link else ""
                
                # 转换发布时间为datetime对象
                try:
                    pub_datetime = pd.to_datetime(pub_date)
                except Exception as dt_err:
                    logger.warning(f"转换发布时间失败: {dt_err}，使用当前时间")
                    pub_datetime = datetime.now()
                
                news_list.append({
                    "id": i + 1,
                    "text": f"{title}. {desc}",
                    "timestamp": pub_datetime,
                    "source": link
                })
            except Exception as item_err:
                logger.warning(f"处理新闻项{i+1}失败: {item_err}")
                continue
        
        logger.info(f"成功抓取{len(news_list)}条新闻")
        return news_list
    except requests.exceptions.RequestException as req_err:
        logger.error(f"网络请求失败: {req_err}")
        st.warning(f"获取真实新闻失败（网络问题），使用模拟数据: {req_err}")
        return fetch_mock_posts()
    except Exception as e:
        logger.error(f"获取真实新闻失败: {e}")
        st.warning(f"获取真实新闻失败，使用模拟数据: {e}")
        return fetch_mock_posts()


# ======================
# 情绪分析工具
# ======================
def analyze_sentiment_textblob(text: str) -> Tuple[str, float]:
    """使用TextBlob分析文本情绪（轻量级）"""
    if not text or not isinstance(text, str):
        return "中性", 0.0
        
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    if polarity > SENTIMENT_THRESHOLD:
        return "正面", polarity
    elif polarity < -SENTIMENT_THRESHOLD:
        return "负面", polarity
    else:
        return "中性", polarity


def analyze_sentiment_huggingface(text: str, sentiment_analyzer) -> Tuple[str, float]:
    """使用Hugging Face模型分析文本情绪（高精度）"""
    if not text or not isinstance(text, str) or not sentiment_analyzer:
        return "中性", 0.0
        
    try:
        result = sentiment_analyzer(text)[0]
        label = result["label"]
        score = result["score"]
        
        # 转换为统一的情绪分类和得分范围
        if label == "POSITIVE":
            return "正面", score
        elif label == "NEGATIVE":
            return "负面", -score
        else:
            return "中性", 0.0
    except Exception as e:
        st.warning(f"Hugging Face情绪分析失败，使用TextBlob: {e}")
        return analyze_sentiment_textblob(text)


# ======================
# 文本摘要生成
# ======================
def generate_summary(text: str, summarizer) -> str:
    """生成文本摘要"""
    if not text or not isinstance(text, str) or not summarizer:
        return text[:100] + "..." if len(text) > 100 else text
        
    try:
        summary = summarizer(text, max_length=50, min_length=10, do_sample=False)[0]["summary_text"]
        return summary
    except Exception as e:
        st.warning(f"生成摘要失败: {e}")
        return text[:100] + "..." if len(text) > 100 else text


# ======================
# 投资建议生成器
# ======================
def generate_trading_signal(sentiment: str) -> str:
    """根据情绪生成投资建议"""
    signal_map = {
        "正面": "📈 做多中国相关资产",
        "负面": "📉 做空中国相关资产",
        "中性": "⚖️ 观望"
    }
    return signal_map.get(sentiment, "⚖️ 观望")


# ======================
# 数据处理函数
# ======================
def process_posts(posts: List[Dict], model_choice: str, summarizer=None, sentiment_analyzer=None) -> pd.DataFrame:
    """处理原始帖子数据，生成带情绪分析和投资建议的DataFrame"""
    processed_data = []
    
    for post in posts:
        # 确保必要字段存在
        if not all(key in post for key in ["text", "timestamp", "id"]):
            continue
            
        # 过滤包含China的帖子
        if "china" not in post["text"].lower():
            continue
            
        # 生成摘要（使用缓存）
        summary = generate_summary_cached(post["text"], summarizer) if model_choice == "huggingface" else ""
        
        # 分析情绪（使用缓存）
        sentiment, score = analyze_sentiment_cached(post["text"], model_choice, sentiment_analyzer)
        
        # 生成投资建议
        signal = generate_trading_signal(sentiment)
        
        processed_data.append({
            "帖子ID": post["id"],
            "时间": post["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
            "原始时间": post["timestamp"],  # 保存原始时间用于排序
            "内容": post["text"],
            "摘要": summary,
            "情绪": sentiment,
            "情绪得分": round(score, 3),
            "投资建议": signal,
            "来源": post.get("source", "模拟数据"),
            "抓取时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    
    return pd.DataFrame(processed_data)


# ======================
# 数据保存函数（修复时间类型问题）
# ======================
def save_data_to_csv(df: pd.DataFrame) -> None:
    """将处理后的数据保存到CSV文件，避免重复数据"""
    if df.empty:
        logger.info("数据为空，跳过保存")
        return
        
    try:
        logger.info(f"开始保存数据到CSV文件: {DATA_FILE}")
        
        # 检查文件是否存在
        if os.path.exists(DATA_FILE):
            try:
                # 读取已有数据
                existing_df = pd.read_csv(DATA_FILE)
                # 关键修复：将现有数据的"原始时间"转换为datetime类型
                existing_df["原始时间"] = pd.to_datetime(existing_df["原始时间"])
                # 合并数据并去重（基于帖子ID）
                combined_df = pd.concat([existing_df, df]).drop_duplicates(subset=["帖子ID"], keep="last")
                logger.info(f"合并现有数据，去重后共有 {len(combined_df)} 条记录")
            except Exception as read_err:
                logger.error(f"读取现有数据失败: {read_err}，使用新数据覆盖")
                combined_df = df
        else:
            combined_df = df
            logger.info(f"文件不存在，创建新文件")
    
        # 按时间排序并保存
        combined_df = combined_df.sort_values(by="原始时间", ascending=False)
        combined_df.to_csv(DATA_FILE, index=False, encoding="utf-8")
        logger.info(f"数据保存成功，共 {len(combined_df)} 条记录")
    except Exception as e:
        logger.error(f"保存数据到CSV失败: {e}")
        st.error(f"保存数据失败: {e}")


# ======================
# 可视化组件
# ======================
def plot_sentiment_distribution(df: pd.DataFrame) -> None:
    """绘制情绪分布柱状图"""
    if df.empty:
        return
        
    sentiment_counts = df["情绪"].value_counts().reset_index()
    sentiment_counts.columns = ["情绪类型", "数量"]
    
    fig = px.bar(
        sentiment_counts,
        x="情绪类型",
        y="数量",
        color="情绪类型",
        text="数量",
        title="特朗普对中国言论的情绪分布",
        color_discrete_map={
            "正面": "green",
            "负面": "red",
            "中性": "gray"
        }
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_sentiment_trend(df: pd.DataFrame) -> None:
    """绘制情绪趋势图"""
    if df.empty:
        return
        
    # 按日期分组计算平均情绪得分
    df["日期"] = pd.to_datetime(df["原始时间"]).dt.date
    daily_sentiment = df.groupby("日期")["情绪得分"].mean().reset_index()
    
    fig = px.line(
        daily_sentiment,
        x="日期",
        y="情绪得分",
        title="特朗普对中国言论的情绪趋势",
        markers=True,
        color_discrete_sequence=["blue"]
    )
    
    # 添加阈值线
    fig.add_hline(y=SENTIMENT_THRESHOLD, line_dash="dash", line_color="green", annotation_text="正面阈值")
    fig.add_hline(y=-SENTIMENT_THRESHOLD, line_dash="dash", line_color="red", annotation_text="负面阈值")
    fig.add_hline(y=0, line_dash="solid", line_color="gray", annotation_text="中性")
    
    st.plotly_chart(fig, use_container_width=True)


# ======================
# 缓存管理
# ======================
def refresh_posts(data_source: str, keyword: str = "Trump China", limit: int = 10) -> List[Dict]:
    """刷新帖子数据并更新缓存"""
    if data_source == "real":
        new_posts = fetch_real_news(keyword, limit)
    else:
        new_posts = fetch_mock_posts()
    
    st.session_state[POSTS_CACHE_KEY] = new_posts
    st.session_state[REFRESH_TIME_KEY] = time.time()
    return new_posts


def get_cached_posts(data_source: str, keyword: str = "Trump China", limit: int = 10, force_refresh: bool = False) -> List[Dict]:
    """获取缓存的帖子数据，可强制刷新"""
    if force_refresh:
        return refresh_posts(data_source, keyword, limit)
        
    current_time = time.time()
    last_refresh = st.session_state.get(REFRESH_TIME_KEY, 0)
    
    # 检查是否需要刷新数据
    if current_time - last_refresh > REFRESH_INTERVAL:
        return refresh_posts(data_source, keyword, limit)
    
    # 如果缓存中没有数据，或者数据来源改变，重新获取
    if POSTS_CACHE_KEY not in st.session_state:
        return refresh_posts(data_source, keyword, limit)
    
    return st.session_state[POSTS_CACHE_KEY]


# ======================
# 主页面渲染
# ======================
def main():
    # 侧边栏配置
    st.sidebar.title("🔧 配置选项")
    
    # 数据源选择
    data_source = st.sidebar.radio(
        "📊 数据源",
        options=["real", "mock"],
        format_func=lambda x: "真实新闻 (Google News)" if x == "real" else "模拟数据",
        index=0
    )
    
    # 模型选择
    model_choice = st.sidebar.radio(
        "🤖 情绪分析模型",
        options=["textblob", "huggingface"],
        format_func=lambda x: "Hugging Face (高精度)" if x == "huggingface" else "TextBlob (轻量级)",
        index=0
    )
    
    # 关键词和数量设置
    keyword = st.sidebar.text_input("🔍 监测关键词", value="Trump China")
    limit = st.sidebar.slider("📝 结果数量", min_value=3, max_value=20, value=10)
    
    # 页面标题和简介
    st.markdown("# 🇺🇸 特朗普中国言论监测仪表盘")
    st.markdown("## 自动抓取、情绪分析、投资建议与数据追踪")
    st.markdown("---")
    
    # 状态信息栏
    status_col1, status_col2, status_col3 = st.columns([2, 3, 2])
    with status_col1:
        data_source_text = "真实新闻 (Google News)" if data_source == "real" else "模拟数据"
        st.markdown(f"**📊 数据源:** {data_source_text}")
    
    with status_col2:
        model_text = "Hugging Face (高精度)" if model_choice == "huggingface" else "TextBlob (轻量级)"
        st.markdown(f"**🤖 情绪分析模型:** {model_text}")
    
    with status_col3:
        last_refresh_time = datetime.fromtimestamp(
            st.session_state.get(REFRESH_TIME_KEY, time.time())
        ).strftime("%Y-%m-%d %H:%M:%S")
        st.markdown(f"**⏱ 最新更新:** {last_refresh_time}")
    
    # 刷新控制
    if st.button("🔄 手动刷新数据", type="primary", use_container_width=True):
        with st.spinner("正在刷新最新数据..."):
            # 仅在需要时加载Hugging Face模型
            summarizer, sentiment_analyzer = load_huggingface_models() if model_choice == "huggingface" else (None, None)
            
            get_cached_posts(data_source, keyword, limit, force_refresh=True)
            st.success("数据已更新!")
    
    st.markdown("---")
    
    # 获取并处理数据
    posts = get_cached_posts(data_source, keyword, limit)
    
    # 仅在需要时加载Hugging Face模型
    summarizer, sentiment_analyzer = load_huggingface_models() if model_choice == "huggingface" else (None, None)
    
    df = process_posts(posts, model_choice, summarizer, sentiment_analyzer)
    
    # 保存数据到CSV
    if not df.empty:
        save_data_to_csv(df)
        # 显示数据文件信息
        file_size = os.path.getsize(DATA_FILE) if os.path.exists(DATA_FILE) else 0
        st.caption(f"💾 数据已自动保存到 {DATA_FILE}（文件大小: {file_size/1024:.1f} KB）")
    
    # 显示结果
    if df.empty:
        st.info("暂无涉及 China 的帖子，请稍后再试。")
    else:
        # 显示数据表格
        st.markdown("### 📋 最新言论分析")
        
        # 根据模型选择决定显示哪些列
        if model_choice == "huggingface":
            display_columns = ["帖子ID", "时间", "内容", "摘要", "情绪", "情绪得分", "投资建议", "来源"]
        else:
            display_columns = ["帖子ID", "时间", "内容", "情绪", "情绪得分", "投资建议", "来源"]
        
        display_df = df[display_columns]
        
        # 使用卡片式布局显示数据
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "时间": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
                "内容": st.column_config.TextColumn(width="medium"),
                "摘要": st.column_config.TextColumn(width="medium"),
                "情绪": st.column_config.SelectboxColumn(options=["正面", "负面", "中性"]),
                "情绪得分": st.column_config.NumberColumn(format="%.3f"),
                "投资建议": st.column_config.TextColumn(width="small"),
                "来源": st.column_config.LinkColumn(width="small")
            }
        )
        
        # 显示数据可视化
        st.markdown("### 📊 情绪分析可视化")
        
        # 第一行：情绪分布和情绪趋势
        viz_col1, viz_col2 = st.columns(2, gap="large")
        with viz_col1:
            st.markdown("#### 📉 情绪分布")
            plot_sentiment_distribution(df)
        
        with viz_col2:
            st.markdown("#### 📈 情绪趋势")
            plot_sentiment_trend(df)
        
        # 第二行：情绪得分分布和关键词云
        viz_col3, viz_col4 = st.columns(2, gap="large")
        with viz_col3:
            st.markdown("#### 📊 情绪得分分布")
            # 绘制情绪得分直方图
            score_fig = px.histogram(
                df,
                x="情绪得分",
                title="情绪得分分布",
                nbins=20,
                color_discrete_sequence=["blue"]
            )
            # 添加阈值线
            score_fig.add_vline(x=SENTIMENT_THRESHOLD, line_dash="dash", line_color="green", annotation_text="正面阈值")
            score_fig.add_vline(x=-SENTIMENT_THRESHOLD, line_dash="dash", line_color="red", annotation_text="负面阈值")
            st.plotly_chart(score_fig, use_container_width=True)
        
        with viz_col4:
            st.markdown("#### ☁️ 关键词云")
            try:
                # 简单的关键词提取和显示
                from collections import Counter
                import re
                
                # 合并所有文本
                all_text = " ".join(df["内容"].tolist())
                
                # 提取关键词（简单实现）
                words = re.findall(r'\b\w+\b', all_text.lower())
                # 过滤停用词
                stop_words = set(["the", "and", "of", "to", "a", "in", "is", "it", "for", "on", "with", "by", "at", "from", "as", "that", "this", "was", "were", "are", "be", "been", "being"])
                filtered_words = [word for word in words if word not in stop_words and len(word) > 3]
                
                # 统计词频
                word_counts = Counter(filtered_words)
                top_words = word_counts.most_common(20)
                
                # 转换为DataFrame并绘制
                word_df = pd.DataFrame(top_words, columns=["关键词", "出现次数"])
                word_fig = px.bar(
                    word_df,
                    y="关键词",
                    x="出现次数",
                    orientation="h",
                    title="高频关键词",
                    color_discrete_sequence=["purple"]
                )
                st.plotly_chart(word_fig, use_container_width=True)
            except Exception as wc_err:
                logger.error(f"生成关键词云失败: {wc_err}")
                st.info("关键词云功能暂不可用")
        
        # 投资建议总结卡片
        st.markdown("### 💡 投资建议总结")
        sentiment_score = df["情绪得分"].mean()
        
        # 使用卡片式布局显示投资建议
        with st.container():
            st.markdown("---")
            
            # 情绪得分指示器
            score_col, advice_col = st.columns([1, 2])
            with score_col:
                st.metric(
                    label="🎯 平均情绪得分",
                    value=f"{sentiment_score:.3f}",
                    delta=f"阈值: ±{SENTIMENT_THRESHOLD}"
                )
            
            with advice_col:
                if sentiment_score > SENTIMENT_THRESHOLD:
                    st.success(
                        """
                        **📈 投资建议：可考虑适度做多中国市场**
                        整体情绪偏正面，特朗普近期言论对中国相关资产较为有利。
                        """
                    )
                elif sentiment_score < -SENTIMENT_THRESHOLD:
                    st.error(
                        """
                        **📉 投资建议：可考虑适度做空中国市场**
                        整体情绪偏负面，特朗普近期言论可能对中国相关资产产生压力。
                        """
                    )
                else:
                    st.warning(
                        """
                        **⚖️ 投资建议：建议观望，等待更多信号**
                        整体情绪中性，市场可能维持震荡走势，建议保持谨慎。
                        """
                    )
            
            st.markdown("---")
        
        # 数据导出功能
        st.markdown("### 💾 数据导出")
        
        # 导出当前结果
        csv_current = df.to_csv(index=False, encoding="utf-8").encode("utf-8")
        st.download_button(
            label="📥 导出当前结果",
            data=csv_current,
            file_name=f"trump_china_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        # 导出历史数据
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "rb") as f:
                csv_history = f.read()
            st.download_button(
                label="📁 导出完整历史数据",
                data=csv_history,
                file_name=f"trump_china_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        # 显示历史数据统计
        if os.path.exists(DATA_FILE):
            st.markdown("### 📊 历史数据统计")
            
            try:
                historical_df = pd.read_csv(DATA_FILE)
                total_records = len(historical_df)
                positive_count = len(historical_df[historical_df["情绪"] == "正面"])
                negative_count = len(historical_df[historical_df["情绪"] == "负面"])
                neutral_count = len(historical_df[historical_df["情绪"] == "中性"])
                
                # 计算百分比
                positive_pct = (positive_count / total_records * 100) if total_records > 0 else 0
                negative_pct = (negative_count / total_records * 100) if total_records > 0 else 0
                neutral_pct = (neutral_count / total_records * 100) if total_records > 0 else 0
                
                # 使用指标卡片显示统计数据
                stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4, gap="medium")
                
                with stat_col1:
                    st.markdown("#### 📝 总记录数")
                    st.metric(label="", value=total_records, delta="")
                
                with stat_col2:
                    st.markdown("#### 👍 正面言论")
                    st.metric(
                        label="", 
                        value=positive_count, 
                        delta=f"{positive_pct:.1f}%",
                        delta_color="normal"
                    )
                
                with stat_col3:
                    st.markdown("#### 👎 负面言论")
                    st.metric(
                        label="", 
                        value=negative_count, 
                        delta=f"{negative_pct:.1f}%",
                        delta_color="normal"
                    )
                
                with stat_col4:
                    st.markdown("#### ⚖️ 中性言论")
                    st.metric(
                        label="", 
                        value=neutral_count, 
                        delta=f"{neutral_pct:.1f}%",
                        delta_color="normal"
                    )
                    
                # 添加历史情绪分布图表
                st.markdown("#### 📊 历史情绪分布")
                historical_sentiment_counts = historical_df["情绪"].value_counts().reset_index()
                historical_sentiment_counts.columns = ["情绪类型", "数量"]
                
                hist_fig = px.pie(
                    historical_sentiment_counts,
                    values="数量",
                    names="情绪类型",
                    title="历史言论情绪分布",
                    color="情绪类型",
                    color_discrete_map={
                        "正面": "green",
                        "负面": "red",
                        "中性": "gray"
                    },
                    hole=0.3
                )
                hist_fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(hist_fig, use_container_width=True)
                
                # 添加情绪变化趋势图
                st.markdown("#### 📈 情绪变化趋势")
                historical_df["原始时间"] = pd.to_datetime(historical_df["原始时间"])
                historical_df["日期"] = historical_df["原始时间"].dt.date
                
                # 按日期分组计算情绪分布
                daily_sentiment = historical_df.groupby(["日期", "情绪"]).size().reset_index(name="数量")
                
                trend_fig = px.line(
                    daily_sentiment,
                    x="日期",
                    y="数量",
                    color="情绪",
                    title="每日情绪变化趋势",
                    color_discrete_map={
                        "正面": "green",
                        "负面": "red",
                        "中性": "gray"
                    }
                )
                st.plotly_chart(trend_fig, use_container_width=True)
                
            except Exception as hist_err:
                logger.error(f"显示历史数据统计失败: {hist_err}")
                st.error("加载历史数据统计失败")
    
    # 显示刷新信息
    st.caption(f"数据将每隔 {REFRESH_INTERVAL//60} 分钟自动刷新")


if __name__ == "__main__":
    main()
    
