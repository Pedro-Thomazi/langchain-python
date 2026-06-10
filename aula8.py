from langchain_experimental.tools import PythonAstREPLTool
import pandas, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
# from langchain import hub
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import Tool
from langchain_classic.agents import AgentExecutor
from langchain.tools import tool
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import matplotlib.pyplot as plt
import seaborn as sns
from aula5 import informacoes_dataframe
from aula6 import resumo_estatistico
from aula7 import gerar_grafico

load_dotenv()

API_KEY = os.getenv("API_KEY_LANGCHAIN")

llm = ChatGroq(temperature=0, groq_api_key=API_KEY, model_name='llama-3.3-70b-versatile')

df = pandas.read_csv("https://raw.githubusercontent.com/vqrca/agentes_langchain/refs/heads/main/Dados/dados_entregas.csv")

ferramenta_python = PythonAstREPLTool(locals={"df": df})
ferramenta_python.invoke("df['anos_experiencia_agente'].corr(df['tempo_entrega']")

llm_com_ferramenta = llm.bind_tools([ferramenta_python], tool_choice=ferramenta_python.name)

parser = JsonOutputKeyToolsParser(key_name=ferramenta_python.name, first_tool_only=True)

ferramenta_informacoes_dataframe = Tool(
  name="Informações DataFrame",
  func=informacoes_dataframe,
  description="""Utilize esta ferramenta sempre que o usuário solicitar informações gerais sobre o dataframe, incluindo número de colunas e linhas, nomes das colunas e seus tipos de dados, contagem de dados nulos e duplicados para dar um panorama geral sobre o arquivo.""",
  return_direct=True
)

ferramenta_resumo_estatistico = Tool(
  name="Resumo Estatístico",
  func=resumo_estatistico,
  description="""Utilize esta ferramenta sempre que o usuário solicitar um resumo estatístico completo e descritivo da base de dados, incluindo várias estatísticas (média, desvio padrão, mínimo, máximo etc.). Não utilize esta ferramenta para calcular uma única métrica como 'qual é a média de X' ou qual a correlação das variáveis'. Nesses casos, utilize a ferramenta_codigos_python.""",
  return_direct=True
)

ferramenta_gerar_grafico = Tool(
    name="Gerar Gráfico",
    func=gerar_grafico,
    description="""Utilize esta ferramenta sempre que o usuário solicitar um gráfico a partir de um DataFrame pandas ('df') com base em uma instrução do usuário. A instrução pode conter pedidos como: 'Crie um gráfico da média de tempo de entrega por clima', 'Plote a distribuição do tempo de entrega' ou 'Plote a relação entre a classificação dos agentes e o tempo de entrega'. Palavras-chave comuns que indicam o uso desta ferramenta incluem: 'crie um gráfico', 'plote', 'visualize', 'faça um gráfico de', 'mostre a distribuição', 'represente graficamente', entre outros.""",
    return_direct=True
)

ferramenta_codigos_python = Tool(
    name="Códigos Python",
    func=PythonAstREPLTool(locals={"df": df}),
    description="""Utilize esta ferramenta sempre que o usuário solicitar cálculos, consultas ou transformações específicas usando Python diretamente sobre o DataFrame `df`. Exemplos de uso incluem: "Qual é a média da coluna X?", "Quais são os valores únicos da coluna Y?", "Qual a correlação entre A e B?". Evite utilizar esta ferramenta para solicitações mais amplas ou descritivas, como informações gerais sobre o DataFrame, resumos estatísticos completos ou geração de gráficos - nesses casos, use as ferramentas apropriadas.""",
)

df_head = df.head().to_markdown()
prompt_react_pt = PromptTemplate(
  input_variables=["input", "agent_scratchpad", "tools", "tool_names"],
  partial_variables={"df_head": df_head},
  template="""Você é um assistente que sempre responde em português. Você tem acesso a um dataframe pandas chamado `df`. Aqui estão as primeiras linhas do DataFrame, obtidas com `df.head().to_markdown()`: {df_head} Responda às seguintes perguntas da melhor forma possível. Para isso, você tem acesso às seguintes ferramentas: {tools} Use o seguinte formato: Question: a pergunta de entrada que você deve responder Thought: você deve sempre pensar no que fazer Action: a ação a ser tomada, deve ser uma das [{tool_names}] Action Input: a entrada para a ação Observation: o resultado da ação ... (este Thought/Action/Action Input/Observation pode se repetir N vezes) Thought: Agora eu sei a resposta final Final Answer: a resposta final para a pergunta de entrada original. Comece! Question: {input} Thought: {agent_scratchpad}"""
)

tools = [ferramenta_informacoes_dataframe, ferramenta_resumo_estatistico, ferramenta_gerar_grafico, ferramenta_codigos_python]

agente = create_react_agent(llm=llm, tools=tools, prompt=prompt_react_pt)
orquestrador = AgentExecutor(agent=agente, tools=tools, verbose=True, handle_parsing_errors=True)

res = orquestrador.invoke({"input": "Gostaria de um relatorio com informações sobre o dataframe"})

print(res)