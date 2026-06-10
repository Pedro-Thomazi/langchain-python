from langchain_experimental.tools import PythonAstREPLTool
import pandas, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from IPython.display import Markdown, display

load_dotenv()

API_KEY = os.getenv("API_KEY_LANGCHAIN")

llm = ChatGroq(temperature=0, groq_api_key=API_KEY, model_name='llama-3.3-70b-versatile')

df = pandas.read_csv("https://raw.githubusercontent.com/vqrca/agentes_langchain/refs/heads/main/Dados/dados_entregas.csv")

ferramenta_python = PythonAstREPLTool(locals={"df": df})
ferramenta_python.invoke("df['anos_experiencia_agente'].corr(df['tempo_entrega']")

llm_com_ferramenta = llm.bind_tools([ferramenta_python], tool_choice=ferramenta_python.name)

parser = JsonOutputKeyToolsParser(key_name=ferramenta_python.name, first_tool_only=True)

@tool

def resumo_estatistico(pergunta:str) -> str:
  """Utilize esta ferramenta sempre que o usuário solicitar um resumo estatístico completo
  e descritivo da base de dados, incluindo várias estatísticas (média, desvio padrão, mínimo, máximo etc.)."""
  
  estatisticas_descritivo = df.describe(include="number").transpose().to_string()
  template_resposta = PromptTemplate(
      template="""Você é um analista de dados encarregado de interpretar resultados estatísticos de uma base de dados
    a partir de uma {pergunta} feita pelo usuário.

    A seguir, você encontrará as estatísticas descritivas da base de dados:
    ============ESTATÍSTICAS DESCRITIVAS============
    {resumo}
    ================================================

    Com base nesses dados, elabore um resumo explicativo com linguagem clara, acessível e fluída, destacando
    os principais pontos dos resultados. Inclua:
    1. Um título: ## Relatório de estatísticas descritivas;
    2. Uma visão geral das estatísticas das colunas numéricas;
    3. Um parágrafo sobre cada uma das colunas, comentando informações sobre seus valores;
    4. Identificação de possíveis outliers com base nos valores mínimo e máximo;
    5. Recomendações de próximos passos na análise com base nos padrões identificados.
    """,
        input_variables=['pergunta', 'resumo']
    )
  
  cadeia = template_resposta | llm | StrOutputParser()

  resposta = cadeia.invoke({"pergunta": pergunta, "resumo": estatisticas_descritivo})

  return resposta


relatorio_estatisticos = resumo_estatistico.invoke("Quais as estatisticas descritivas dos dados?")

print(relatorio_estatisticos)