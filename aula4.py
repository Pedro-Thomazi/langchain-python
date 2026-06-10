from langchain_experimental.tools import PythonAstREPLTool
import pandas, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_experimental.agents import create_pandas_dataframe_agent
from operator import itemgetter

load_dotenv()

API_KEY = os.getenv("API_KEY_LANGCHAIN")

llm = ChatGroq(temperature=0, groq_api_key=API_KEY, model_name='llama-3.3-70b-versatile')

df = pandas.read_csv("https://raw.githubusercontent.com/vqrca/agentes_langchain/refs/heads/main/Dados/dados_entregas.csv")

ferramenta_python = PythonAstREPLTool(locals={"df": df})
ferramenta_python.invoke("df['anos_experiencia_agente'].corr(df['tempo_entrega']")

llm_com_ferramenta = llm.bind_tools([ferramenta_python], tool_choice=ferramenta_python.name)

parser = JsonOutputKeyToolsParser(key_name=ferramenta_python.name, first_tool_only=True)

system = f""" 
Você tem acesso a um dataframe pandas `df`. 
Aqui está a saida de `df.head().to_markdown()`: {df.head().to_markdown()} \
Dada uma pergunta do usuário, escreva o código Python para respondê-la.
Não presuma que você tem acesso a nenhuma biblioteca além das bibliotecas Python integradas e pandas. 
Responda em portuges a pergunta quando tiver informações suficientes para responde-la
"""

prompt = ChatPromptTemplate.from_messages([
  ("system", system), 
  ("human", "{question}"),
  MessagesPlaceholder("chat_history", optional=True)
  ])

def _get_chat_history(x: dict) -> list:
  f"""Analise a saída da cadeia até este ponto em uma lista de mensagens do histórico de bate-papo 
    para inserir no prompt"""
  
  ai_msg = x["ai_msg"]
  tool_call_id = x["ai_msg"].additional_kwargs["tool_calls"][0]["id"]
  tool_msg = ToolMessage(tool_call_id=tool_call_id, content=str(x["tool_output"]))
  return [ai_msg, tool_msg]

cadeia = (
  RunnablePassthrough
    .assign(ai_msg=prompt | llm_com_ferramenta)
    .assign(tool_output=itemgetter("ai_msg") | parser | ferramenta_python)
    .assign(chat_history=_get_chat_history)
    .assign(response=prompt | llm | StrOutputParser())
    .pick(["tool_output", "response"])
  )

agente_executor = create_pandas_dataframe_agent(
  llm=llm,
  df=df,
  agente_type="tool-calling",
  verbose=True,
  allow_dangerous_code=True
)

res = agente_executor.invoke({"input": """ Qual é a correlação entre anos de experiência do agente e tempo de entrega?
E maior que a correlação entre classificacao do agente e tempo de entrega?
"""})

print(res)