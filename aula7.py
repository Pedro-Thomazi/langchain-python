from langchain_experimental.tools import PythonAstREPLTool
import pandas, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import matplotlib.pyplot as plt
import seaborn as sns

load_dotenv()

API_KEY = os.getenv("API_KEY_LANGCHAIN")

llm = ChatGroq(temperature=0, groq_api_key=API_KEY, model_name='llama-3.3-70b-versatile')

df = pandas.read_csv("https://raw.githubusercontent.com/vqrca/agentes_langchain/refs/heads/main/Dados/dados_entregas.csv")

ferramenta_python = PythonAstREPLTool(locals={"df": df})
ferramenta_python.invoke("df['anos_experiencia_agente'].corr(df['tempo_entrega']")

llm_com_ferramenta = llm.bind_tools([ferramenta_python], tool_choice=ferramenta_python.name)

parser = JsonOutputKeyToolsParser(key_name=ferramenta_python.name, first_tool_only=True)

@tool
def gerar_grafico(pergunta:str) -> str:
  """Utilize esta ferramenta sempre que a pessoa usuária solicitar um gráfico a partir de um DataFrame PandasDef, com base em uma instrução do usuário. A instrução pode conter pedidos como: crie um gráfico de média de tempo de entrega por clima, plote a distribuição do tempo de entrega, ou plote a relação entre a classificação dos agentes e o tempo de entrega. Palavras-chave comuns que indicam o uso dessa ferramenta incluem: crie um gráfico, plote, visualize, faça um gráfico de, mostre a distribuição, represente graficamente, entre outros."""

  colunas_info = "\n".join([f"- {col} ({dtype})" for col, dtype in df.dtypes.items() ])
  amostra_dados = df.head(3).to_dict(orient="records")

  template_resposta = PromptTemplate(
    template = """ Você é um especialista em visualização de dados. Sua tarefa é gerar *apenas o código Python** para plotar um gráfico com base na solicitação do usuário. ## Solicitação do usuário: "{pergunta}" ## Metadados do DataFrame: {colunas} ## Amostra dos dados (3 primeiras linhas): {amostra} ## Instruções obrigatórias: 1. Use as bibliotecas `matplotlib.pyplot` (como `plt`) e `seaborn` (como `sns`); 2. Defina o tema com `sns.set_theme()`; 3. Certifique-se de que todas as colunas mencionadas na solicitação existem no DataFrame chamado `df`; 4. Escolha o tipo de gráfico adequado conforme a análise solicitada: - **Distribuição de variáveis numéricas**: `histplot`, `kdeplot`, `boxplot` ou `violinplot` - **Distribuição de variáveis categóricas**: `countplot` - **Comparação entre categorias**: `barplot` - **Relação entre variáveis**: `scatterplot` ou `lineplot` - **Séries temporais**: `lineplot`, com o eixo X formatado como datas 5. Configure o tamanho do gráfico com `figsize=(8,4)`; 6. Adicione título e rótulos (`labels`) apropriados aos eixos; 7. Posicione o título à esquerda com `loc='left'`, deixe o `pad=20` e use `fontsize=14`; 8. Mantenha os ticks eixo X sem rotação com `plt.xticks(rotation=0)`; 9. Remova as bordas superior e direita do gráfico com `sns.despine()`; 10. Finalize o código com `plt.show()`. Retorne APENAS o código Python, sem nenhum texto adicional ou explicação. Código Python:``` """,
    input_variables=["pergunta", "colunas", "amostra"]
  )

  cadeia = template_resposta | llm | StrOutputParser()

  codigo_bruto = cadeia.invoke({
    "pergunta": pergunta,
    "colunas": colunas_info,
    "amostra": amostra_dados
  })

  codigo_limpo = codigo_bruto.replace("```python", "").replace("```", "").strip()

  exec_globals = {"df": df, "plt": plt, "sns": sns}
  exec_locals = {}
  exec(codigo_limpo, exec_globals, exec_locals)

  fig = plt.gcf()

  return fig


# resposta_grafico = gerar_grafico.invoke("Crie um grafico da media do tempo de entrega por clima.")
resposta_grafico = gerar_grafico.invoke("""Crie um gráfico da média do tempo de entrega por clima.Ordene do maior para o menor valor.""")
print(resposta_grafico)