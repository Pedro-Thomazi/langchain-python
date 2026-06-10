from langchain_experimental.tools import PythonAstREPLTool
import pandas, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

API_KEY = os.getenv("API_KEY_LANGCHAIN")

llm = ChatGroq(temperature=0, groq_api_key=API_KEY, model_name='llama-3.3-70b-versatile')

df = pandas.read_csv("https://raw.githubusercontent.com/vqrca/agentes_langchain/refs/heads/main/Dados/dados_entregas.csv")

ferramenta_python = PythonAstREPLTool(locals={"df": df})
ferramenta_python.invoke("df['anos_experiencia_agente'].corr(df['tempo_entrega']")

llm_com_ferramenta = llm.bind_tools([ferramenta_python], tool_choice=ferramenta_python.name)

res = llm_com_ferramenta.invoke(
  """Eu tenho um dataframe 'df' e quero saber a correlação entre as colunas 'anos_experiencia_agente' 
    e 'tempo_entrega'"""
)

parser = JsonOutputKeyToolsParser(key_name=ferramenta_python.name, first_tool_only=True)
cadeia = llm_com_ferramenta | parser

res = cadeia.invoke(
  """Eu tenho um dataframe 'df' e quero saber a correlação entre as colunas 'anos_experiencia_agente' 
    e 'tempo_entrega'"""
)


print(res)