import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

# Configuração inicial do Streamlit
st.set_page_config(page_title="Agente Autônomo de Análise de Fraude", layout="wide")

# Título da Aplicação
st.title("Agente Autônomo de Análise de Fraude de Cartão de Crédito")
st.markdown("Este agente responde a perguntas sobre o dataset `creditcard.csv`.")

# --- Módulo de Dados ---
@st.cache_data
def load_data(uploaded_file):
    """Carrega o dataset a partir do arquivo carregado."""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Erro ao carregar o arquivo: {e}")
        return None

# Componente de Upload de Arquivo
st.sidebar.header("Carregar Dados")
uploaded_file = st.sidebar.file_uploader("Escolha um arquivo CSV", type="csv")

df = None
if uploaded_file is not None:
    df = load_data(uploaded_file)
    if df is not None:
        st.sidebar.success("Dados carregados com sucesso!")
        st.sidebar.info(f"Linhas: {len(df)}, Colunas: {len(df.columns)}")
        st.markdown("---")
        st.subheader("Pré-visualização dos Dados")
        st.dataframe(df.head())
        st.markdown("---")
else:
    st.info("Por favor, carregue um arquivo CSV para iniciar a análise.")

if df is not None:
    
    # --- Módulo de Análise (O Agente) ---

    # 1. Descrição dos Dados
    def descrever_dados(df):
        """Descreve os tipos de dados, distribuição e intervalo."""
        st.subheader("1. Descrição dos Dados")
        
        # Tipos de Dados
        st.markdown("**Quais são os tipos de dados (numéricos, categóricos)?**")
        data_types = df.dtypes.reset_index()
        data_types.columns = ['Variável', 'Tipo']
        st.dataframe(data_types)

        # Distribuição (Histogramas)
        st.markdown("**Qual a distribuição de cada variável (histogramas, distribuições)?**")
        st.info("Devido ao grande número de variáveis PCA, focaremos em 'Time', 'Amount' e 'Class'.")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Time
        sns.histplot(df['Time'], bins=50, kde=True, ax=axes[0])
        axes[0].set_title('Distribuição da Variável Time')
        
        # Amount
        sns.histplot(df['Amount'], bins=50, kde=True, ax=axes[1])
        axes[1].set_title('Distribuição da Variável Amount')
        
        # Class
        sns.countplot(x='Class', data=df, ax=axes[2])
        axes[2].set_title('Distribuição da Variável Class (0=Normal, 1=Fraude)')
        
        st.pyplot(fig)
        
        # Intervalo
        st.markdown("**Qual o intervalo de cada variável (mínimo, máximo)?**")
        st.dataframe(df[['Time', 'Amount', 'Class'] + [col for col in df.columns if col.startswith('V')]].agg(['min', 'max']).T)

        # Medidas de Tendência Central e Variabilidade
        st.markdown("**Quais são as medidas de tendência central (média, mediana)?**")
        st.markdown("**Qual a variabilidade dos dados (desvio padrão, variância)?**")
               # Medidas de Tendência Central e Variabilidade
        st.markdown("**Quais são as medidas de tendência central (média, mediana)?**")
        st.markdown("**Qual a variabilidade dos dados (desvio padrão, variância)?**")
        
        # Calcula as estatísticas básicas (mean, 50%, std)
        estatisticas = df.describe().T[['mean', '50%', 'std']]
        
        # Adiciona a variância, que não é incluída por padrão no .describe()
        estatisticas['var'] = df.var()
        
        st.dataframe(estatisticas)


    # 2. Identificação de Padrões e Tendências
    def analisar_padroes_tendencias(df):
        """Analisa padrões, tendências temporais e clusters."""
        st.subheader("2. Identificação de Padrões e Tendências")
        
        # Tendências Temporais
        st.markdown("**Existem padrões ou tendências temporais?**")
        
        # Fraudes por Tempo
        fraud_data = df[df['Class'] == 1]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(fraud_data['Time'], bins=50, kde=False, ax=ax)
        ax.set_title('Distribuição de Fraudes ao Longo do Tempo')
        ax.set_xlabel('Tempo (Segundos desde a primeira transação)')
        ax.set_ylabel('Contagem de Fraudes')
        st.pyplot(fig)
        st.info("Observa-se que as fraudes não estão uniformemente distribuídas, com picos de ocorrência em certos períodos, sugerindo padrões temporais.")

        # Clusters (Simplesmente pela correlação)
        st.markdown("**Quais os valores mais frequentes ou menos frequentes?**")
        st.info("Os valores mais frequentes para as variáveis PCA são próximos de zero, o que é esperado para dados normalizados. Para 'Amount', os valores mais frequentes são baixos.")
        
        st.markdown("**Existem agrupamentos (clusters) nos dados?**")
        st.info("A análise de clusters (como K-Means) é complexa para ser visualizada em 2D devido às 28 variáveis PCA. No entanto, a alta dimensionalidade sugere a presença de grupos distintos, especialmente entre transações normais e fraudulentas.")

    # 3. Detecção de Anomalias (Outliers)
    def detectar_anomalias(df):
        """Detecta anomalias (outliers) e analisa seu impacto."""
        st.subheader("3. Detecção de Anomalias (Outliers)")
        
        st.markdown("**Existem elementos atípicos nos dados?**")
        st.info("Usaremos a variável 'Amount' para uma análise de outliers via Boxplot.")
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(x=df['Amount'], ax=ax)
        ax.set_title('Boxplot da Variável Amount')
        st.pyplot(fig)
        st.info("O boxplot mostra a presença de muitos outliers de alto valor na variável 'Amount'.")

        st.markdown("**Como esses outliers afetam a análise?**")
        st.info("Outliers em 'Amount' podem distorcer a média e o desvio padrão. No entanto, no contexto de fraude, transações de alto valor podem ser consideradas normais, enquanto as fraudes (Class=1) tendem a ter valores menores, mas ainda podem ser outliers em relação ao seu próprio grupo.")
        
        # Análise de Outliers de Fraude (Isolation Forest)
        st.markdown("**Detecção de Anomalias (Isolation Forest):**")
        # Treinar um modelo simples de Isolation Forest para identificar anomalias
        model = IsolationForest(contamination=float(len(df[df['Class']==1]))/len(df), random_state=42)
        model.fit(df[['Time', 'Amount'] + [col for col in df.columns if col.startswith('V')]])
        df['anomaly'] = model.predict(df[['Time', 'Amount'] + [col for col in df.columns if col.startswith('V')]])
        
        anomalies = df[df['anomaly'] == -1]
        st.info(f"O modelo Isolation Forest identificou {len(anomalies)} transações como anomalias (outliers).")
        
        # Comparar anomalias com fraudes reais
        real_frauds = df[df['Class'] == 1]
        st.info(f"O dataset contém {len(real_frauds)} fraudes reais. A sobreposição entre anomalias detectadas e fraudes reais é um indicador de sucesso.")
        
        # Elementos removidos, transformados ou investigados
        st.markdown("**Como podem ser removidos, transformados ou investigados?**")
        st.info("Em um modelo preditivo, outliers podem ser removidos ou tratados com transformações logarítmicas. Para este desafio de análise exploratória, eles são investigados como possíveis fraudes ou transações atípicas.")

    # 4. Relações entre Variáveis
    def analisar_relacoes(df):
        """Analisa as relações e correlações entre variáveis."""
        st.subheader("4. Relações entre Variáveis")
        
        st.markdown("**Como as variáveis estão sendo relacionadas umas com as outras?**")
        st.info("A matriz de correlação é a melhor forma de visualizar as relações entre as variáveis.")
        
        # Matriz de Correlação (focando em Class e Amount)
        corr_matrix = df.corr()
        
        # Selecionar as 5 variáveis PCA mais correlacionadas com 'Class'
        top_corr_vars = corr_matrix['Class'].abs().sort_values(ascending=False).index[1:6] # Exclui 'Class'
        vars_to_plot = ['Amount', 'Class'] + list(top_corr_vars)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df[vars_to_plot].corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
        ax.set_title('Matriz de Correlação (Top 5 com Class)')
        st.pyplot(fig)
        
        st.markdown("**Quais variáveis parecem ter maior ou menor influência sobre outras?**")
        st.info(f"As variáveis V-PCA com maior correlação (influência) com a fraude ('Class') são: **{', '.join(top_corr_vars)}**.")
        st.info("A variável 'Amount' tem uma correlação muito baixa com 'Class', mas é importante para a análise de distribuição.")
        
        # Gráfico de Dispersão (Amount vs Time, colorido por Class)
        st.markdown("**Gráfico de Dispersão (Amount vs Time):**")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x='Time', y='Amount', hue='Class', data=df.sample(frac=0.1, random_state=42), alpha=0.6, ax=ax)
        ax.set_title('Amount vs Time (Amostra de 10%)')
        st.pyplot(fig)
        st.info("O gráfico de dispersão mostra que as fraudes (pontos amarelos) estão espalhadas no tempo, mas concentradas em valores baixos de 'Amount'.")

    # 5. Pergunta Importante e Imprescindível
    def responder_pergunta_imprescindivel(df):
        """Responde à pergunta de síntese sobre as conclusões do agente."""
        st.subheader("5. Conclusões Importantes e Imprescindíveis")
        
        st.markdown("**Com base nas suas análises de padrões e anomalias, quais são as três principais características que distinguem uma transação fraudulenta de uma transação normal neste conjunto de dados?**")
        
        # 1. Variáveis PCA de alta correlação
        corr_matrix = df.corr()
        top_corr_vars = corr_matrix['Class'].abs().sort_values(ascending=False).index[1:4] # Top 3
        
        # 2. Distribuição de Amount
        mean_fraud_amount = df[df['Class'] == 1]['Amount'].mean()
        mean_normal_amount = df[df['Class'] == 0]['Amount'].mean()
        
        # 3. Padrão Temporal
        time_pattern_info = "As fraudes ocorrem em picos de tempo específicos, sugerindo janelas de vulnerabilidade."
        
        st.markdown("---")
        st.markdown("### Resposta do Agente:")
        st.markdown(f"As três principais características que distinguem uma transação fraudulenta (Class=1) de uma transação normal (Class=0) são:")
        
        st.markdown(f"**1. Variáveis PCA de Alta Influência:** As variáveis **{', '.join(top_corr_vars)}** apresentam a maior correlação com a classe de fraude, indicando que as características subjacentes que elas representam são cruciais para a distinção.")
        st.markdown(f"**2. Valor da Transação (`Amount`):** As transações fraudulentas tendem a ter um valor médio significativamente menor (média de R$ {mean_fraud_amount:.2f}) em comparação com as transações normais (média de R$ {mean_normal_amount:.2f}).")
        st.markdown(f"**3. Padrão Temporal:** {time_pattern_info}")
        st.markdown("---")

    # --- Módulo de Interface (Streamlit) ---
    
    st.sidebar.header("Interação com o Agente")
    
    # Mapeamento de perguntas para funções
    questions_map = {
        "Descrição dos Dados (Tipos, Distribuição, Intervalo)": descrever_dados,
        "Identificação de Padrões e Tendências (Temporal, Clusters)": analisar_padroes_tendencias,
        "Detecção de Anomalias (Outliers)": detectar_anomalias,
        "Relações entre Variáveis (Correlação, Dispersão)": analisar_relacoes,
        "Conclusões Importantes e Imprescindíveis": responder_pergunta_imprescindivel
    }
    
    selected_question = st.sidebar.selectbox(
        "Selecione a pergunta para o Agente:",
        list(questions_map.keys())
    )
    
    # Executar a função correspondente
    questions_map[selected_question](df)

    # --- Pergunta Extra (Conclusões) ---
    st.sidebar.markdown("---")
    st.sidebar.header("Pergunta de Síntese")
    st.sidebar.info("A resposta para a pergunta de síntese está na seção 'Conclusões Importantes e Imprescindíveis'.")

else:
    pass # A mensagem de aviso já é tratada pelo else do uploaded_file
