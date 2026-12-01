import streamlit as st
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import os

load_dotenv()
os.environ['GROQ_API_KEY'] = os.getenv('GROQ_API_KEY')



class MCQ(BaseModel):
    question:str = Field(description='provide question')
    options:list[str] = Field(description='provide direct options without any extra text', min_length=4, max_length=4)
    answer:str = Field(description='choose 1 correct answer from options')

class QuestionSet(BaseModel):
    question:list[MCQ] = Field(min_length=5, max_length=5, description='provide 5 question list')

agent = create_agent(
    model='groq:qwen/qwen3.8-27b',
    checkpointer=InMemorySaver(),
    system_prompt=SystemMessage('you are my instituite of engineering(IOE) physics subject preparation assistant'),
    response_format=QuestionSet,
)

config = {'configurable':{'thread_id':'test-1'}}


st.title('IOE PREPARATION AGENT')

if st.button('Generate questions'):
     response = agent.invoke({'messages':[HumanMessage(content='generate 5 questions')]},config=config)

    #  question 1
     st.write(f'Q1. {response['structured_response'].question[0].question}')

     st.write(f'A. {response['structured_response'].question[0].options[0]}')
     st.write(f'B. {response['structured_response'].question[0].options[1]}')
     st.write(f'C. {response['structured_response'].question[0].options[2]}')
     st.write(f'D. {response['structured_response'].question[0].options[3]}')
     st.write(f'Correct answer: {response['structured_response'].question[0].answer}')

     #  question 2
     st.write(f'Q2. {response['structured_response'].question[1].question}')

     st.write(f'A. {response['structured_response'].question[1].options[0]}')
     st.write(f'B. {response['structured_response'].question[1].options[1]}')
     st.write(f'C. {response['structured_response'].question[1].options[2]}')
     st.write(f'D. {response['structured_response'].question[1].options[3]}')
     st.write(f'Correct answer: {response['structured_response'].question[1].answer}')

     #  question 3
     st.write(f'Q3. {response['structured_response'].question[2].question}')

     st.write(f'A. {response['structured_response'].question[2].options[0]}')
     st.write(f'B. {response['structured_response'].question[2].options[1]}')
     st.write(f'C. {response['structured_response'].question[2].options[2]}')
     st.write(f'D. {response['structured_response'].question[2].options[3]}')
     st.write(f'Correct answer: {response['structured_response'].question[2].answer}')

     #  question 4
     st.write(f'Q4. {response['structured_response'].question[3].question}')

     st.write(f'A. {response['structured_response'].question[3].options[0]}')
     st.write(f'B. {response['structured_response'].question[3].options[1]}')
     st.write(f'C. {response['structured_response'].question[3].options[2]}')
     st.write(f'D. {response['structured_response'].question[3].options[3]}')
     st.write(f'Correct answer: {response['structured_response'].question[3].answer}')

     #  question 5
     st.write(f'Q5. {response['structured_response'].question[4].question}')

     st.write(f'A. {response['structured_response'].question[4].options[0]}')
     st.write(f'B. {response['structured_response'].question[4].options[1]}')
     st.write(f'C. {response['structured_response'].question[4].options[2]}')
     st.write(f'D. {response['structured_response'].question[4].options[3]}')
     st.write(f'Correct answer: {response['structured_response'].question[4].answer}')
   

# for i, q in enumerate(response['structured_response'].question, start=1):
#     print(f"\nQ{i}. {q.question}")

#     for j, option in enumerate(q.options):
#         print(f"{chr(65 + j)}. {option}")

#     print("Correct answer:", q.answer)



