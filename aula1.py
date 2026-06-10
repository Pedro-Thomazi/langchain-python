import pandas, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

API_KEY = os.getenv("API_KEY_LANGCHAIN")

llm = ChatGroq(temperature=0, groq_api_key=API_KEY, model_name='llama-3.3-70b-versatile')

df = pandas.read_csv("https://raw.githubusercontent.com/vqrca/agentes_langchain/refs/heads/main/Dados/dados_entregas.csv")

ai_message = llm.invoke(
  """
   Olá Groq! Responda apenas com a palavra: Conectado.
    """
)
ai_message

print(ai_message.content)

# correlacao = df['anos_experiencia_agente'].corr(df['tempo_entrega'])
# print("A correlação entre as colunas 'anos_experiencia_agente' e 'tempo_entrega' é:", correlacao)