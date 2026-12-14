from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model=ChatGroq(
    model='openai/gpt-oss-120b'
)
prompt=PromptTemplate(
    template='Answer the following question \n {question} from the following text -\n{text}',
    input_variables=['question','text']
)

parser = StrOutputParser()
url='https://www.flipkart.com/apple-iphone-18-pro-max-burgundy-256-gb/p/itm1d3fdd8d79809?pid=MOBHQT5JNQS7CKWR&lid=LSTMOBHQT5JNQS7CKWRQMKBVK&marketplace=FLIPKART&q=iphone+18+pro+max&store=tyy%2F4io&srno=s_1_1&otracker=AS_QueryStore_OrganicAutoSuggest_2_9_na_na_na&otracker1=AS_QueryStore_OrganicAutoSuggest_2_9_na_na_na&fm=organic&iid=e5b65c94-d471-4766-8cb3-48e54caab0eb.MOBHQT5JNQS7CKWR.SEARCH&ppt=dynamic&ppn=Login%3ACategory_List&ssid=ufhxuehbds0000001796408228204&qH=1541d6fa5bda9ff8&ov_redirect=true'

loader=WebBaseLoader(url)

docs=loader.load()

chain = prompt | model | parser

result=chain.invoke({'question':'What is the ram and rom','text':docs[0].page_content})

print(result)