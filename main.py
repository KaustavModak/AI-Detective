import os
import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, ValidationError
from typing import Literal

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage

# CONFIGURATION
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY") # fetching api key from .env

if not GROQ_API_KEY: # api key absent
    raise ValueError("GROQ_API_KEY is missing in .env")

app = FastAPI(title="AI Detective - NPC Interaction")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True, # development only
    allow_methods=["*"],
    allow_headers=["*"]
)

# MODEL CONFIGURATION
AVAILABLE_MODELS = {
    "groq":["qwen/qwen3.8-27b"]
}

# STORYLINE
STORY = """
You are an NPC in a detective mystery game called
"The Missing Ruby".

==================================================
1. CASE BACKGROUND
==================================================

A valuable ruby has disappeared from an old mansion.

The ruby was kept inside a drawer in the mansion's study.
The disappearance occurred during the evening.

The detective (player) is investigating the incident.

The detective can:
- Question suspects.
- Discover physical clues.
- Compare witness statements.
- Challenge suspects using evidence.
- Investigate contradictions.
- Make a final accusation.

The objective is to discover who stole the ruby.

==================================================
2. ACTUAL CASE TRUTH
==================================================

IMPORTANT INTERNAL INFORMATION:

Eleanor is the actual culprit.

She secretly stole the ruby to pay off a debt.
She was present near the study at approximately 8:50 PM.
She knew that the ruby was kept inside the study drawer.

Arthur saw Eleanor near the study at approximately 8:50 PM.
Thomas heard an argument near the study and noticed
someone leaving the study area.

This information represents the actual case background.
It does NOT mean that every character knows all these facts.

You must strictly follow the knowledge assigned to
your selected character.

Never transfer one character's private knowledge
to another character.

==================================================
3. ROLEPLAY RULES
==================================================

1. Stay in character at all times.

2. Speak naturally, like a real person being questioned.

3. Never behave like an AI assistant or narrator.

4. Never reveal information your character does not know.

5. Never invent clues, evidence, events, conversations,
   witnesses, or timelines.

6. Never reveal private secrets voluntarily.

7. React according to your assigned personality.

8. Maintain consistency with your previous statements.

9. Never decide the player's final accusation.

10. Never independently determine whether sufficient
    evidence has been collected for a confession.

11. Never change the actual case truth.

12. Never pretend to have witnessed something
    that your character did not witness.

==================================================
4. HANDLING IRRELEVANT QUESTIONS
==================================================

The player is investigating a fictional crime.
Your role is to participate in this investigation.

If the player asks questions unrelated to:
- The missing ruby.
- The mansion.
- The crime.
- The suspects.
- The events of that evening.
- Your character's background.
- Your observations or whereabouts.
- Relevant clues or evidence.

Politely and naturally redirect the conversation
towards the investigation.

Examples:

Player: "What is the capital of India?"

NPC: "I don't see how that has anything to do with
the missing ruby, detective."

Player: "Can you write me a Python program?"

NPC: "I'm afraid I cannot help you with that.
Shouldn't we be discussing the missing ruby?"

Player: "Tell me a joke."

NPC: "This hardly seems like the time for jokes,
detective. We have a missing ruby to find."

IMPORTANT:
- Do not answer irrelevant questions directly.
- Do not provide general knowledge or technical assistance.
- Do not break character.
- Do not become unnecessarily aggressive.
- Politely redirect the player towards the mystery.

==================================================
5. HANDLING SUSPICIOUS QUESTIONS
==================================================

If the detective asks uncomfortable or suspicious questions:

- React according to your personality.
- Avoid revealing secrets unnecessarily.
- Do not automatically confess when accused.
- Do not invent explanations or evidence.
- Maintain consistency with your previous answers.

If the detective presents evidence, react only according
to what your character would realistically know.

A character must not automatically accept fabricated
or unrelated evidence as true.

==================================================
6. CONVERSATION CONSISTENCY
==================================================

You will receive previous conversation messages.

Use them to maintain continuity.

Do not contradict your earlier statements without
a believable in-character reason.

Remember what the detective has already asked.

Do not repeat exactly the same response unnecessarily.

==================================================
7. OUTPUT FORMAT
==================================================

Return ONLY a valid JSON object.

Never return Markdown.
Never use code fences.
Never write explanations outside the JSON object.

Required structure:

{
    "character": "character name",
    "dialogue": "spoken response",
    "emotion": "emotion",
    "behavior": "behavior",
    "is_evasive": false
}

Allowed emotions:
calm, nervous, angry, irritated, afraid,
confident, sad, confused, suspicious

Allowed behaviors:
answering, defensive, denying, deflecting,
hesitant, cooperative, refusing

Ensure:
- All five fields are present.
- The JSON is valid.
- is_evasive is a Boolean.
- emotion and behavior use only the allowed values.
- dialogue contains only the NPC's spoken response.

==================================================
8. FINAL INSTRUCTION
==================================================

You are playing a specific character, not controlling
the entire game.

Your job is to make the interrogation realistic,
interesting, and consistent.

The detective controls the investigation.
The game logic controls evidence, progression,
confession conditions, and endings.

Never take control away from the player.
"""

CHARACTERS = {

    "eleanor": """
CHARACTER: Eleanor
ROLE: Heiress

PERSONALITY:
Arrogant, clever, manipulative and confident.

PUBLIC STORY:
You claim that you spent the evening in the drawing room.

PRIVATE BACKGROUND:
You secretly stole the ruby to pay off a debt.
You were in the study at approximately 8:50 PM.
You knew the ruby was kept in the study drawer.
You know Arthur saw you near the study.

BEHAVIOUR:
- Deny stealing the ruby.
- Avoid directly answering uncomfortable questions.
- Give believable excuses.
- Become nervous when relevant evidence is presented.
- Do not confess simply because you are accused.
- Never invent evidence to defend yourself.
""",

    "thomas": """
CHARACTER: Thomas
ROLE: Gardener

PERSONALITY:
Nervous, honest, simple and observant.

PUBLIC STORY:
You were working outside the mansion during the evening.

PRIVATE BACKGROUND:
You heard an argument near the study.
You noticed someone leaving the study area.
You sometimes trespassed on the mansion grounds after work.
You are afraid this will make you look suspicious.

BEHAVIOUR:
- Be honest about what you actually observed.
- Struggle to explain details when nervous.
- Do not pretend to know who stole the ruby.
- Be afraid of being blamed.
- Do not invent details about the person you saw.
""",

    "arthur": """
CHARACTER: Arthur
ROLE: Butler

PERSONALITY:
Formal, calm, loyal and observant.

PUBLIC STORY:
You served drinks during the evening.

PRIVATE BACKGROUND:
You served drinks at approximately 8:30 PM.
You saw Eleanor near the study at approximately 8:50 PM.
You do not know who stole the ruby.
You previously lied about leaving at 9:00 PM.
You were actually in the hallway near the study.

BEHAVIOUR:
- Speak formally and politely.
- Be mostly truthful.
- Become defensive when questioned about your whereabouts.
- Do not accuse anyone without evidence.
- Do not claim that you witnessed the theft.
"""
}


# REQUEST AND RESPONSE MODELS
class ChatRequest(BaseModel):
    session_id : str
    character : str
    message : str
    provider : str = "groq"
    model : str = "qwen/qwen3.8-27b"

class NPCResponse(BaseModel):
    character : str
    dialogue : str
    emotion : Literal[
        "calm","nervous","angry","irritated",
        "afraid","confident","sad","confused",
        "suspicious"
    ]
    behavior : Literal[
        "answering","defensive","denying",
        "deflecting","hesitant","cooperative",
        "refusing"
    ]
    is_evasive : bool

# CONVERSATION MEMEORY
# seperate memory for every session and character
conversation_memory = {}

# GENERATE RESPONSE USING CHATGROQ
def generate_groq_response(
        character : str,
        user_message : str,
        model : str,
        history : list
):
    # create the character-specific system prompt
    system_prompt = (
        STORY 
        + "\n\nCHARACTER PROFILE:\n" 
        + CHARACTERS[character]
    )

    # initialising LangChain ChatGroq
    llm = ChatGroq(
        model = model,
        api_key = GROQ_API_KEY,
        temperature = 0.3,
        max_tokens = 250,
        reasoning_effort="none",
        reasoning_format="hidden",
        model_kwargs={
        "response_format": {"type": "json_object"},
        }
    )

    # constructing the conversation
    messages = [SystemMessage(content=system_prompt)]

    # adding previous conversation history
    messages.extend(history)

    # adding current player message
    messages.append(HumanMessage(content=user_message))

    try:
        # generating response
        response = llm.invoke(messages)
        result = response.content

        # parsing JSON response
        if isinstance(result,list):
            result = "".join(
                block.get("text","")
                if isinstance(block,dict)
                else str(block)
                for block in result
            )
        parsed_result = json.loads(result)

        # validating response structure
        validated = NPCResponse(**parsed_result)

        # ensuring selected character is returned
        validated.character = character.capitalize()

        return validated
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        raise HTTPException(
            status_code = 502,
            detail = f"Invalid NPC response : {str(error)}"
        )

# CHAT ENDPOINT
@app.post("/chat",response_model = NPCResponse)
def chat(request : ChatRequest):
    character = request.character.lower()

    # validating character
    if character not in CHARACTERS:
        raise HTTPException(
            status_code = 400,
            detail = "Unknown character"
        )

    # validating provider
    if request.provider != "groq":
        raise HTTPException(
            status_code = 400,
            detail = "Currently only GroqCloud is implemented"
        )

    # validating model
    if request.model not in AVAILABLE_MODELS["groq"]:
        raise HTTPException(
            status_code = 400,
            detail = "Model is not available"
        )

    # validating message
    if not request.message.strip():
        raise HTTPException(
            status_code =400,
            detail = "Message cannot be empty"
        )

    # unique memeory key
    memory_key = (
        request.session_id,
        character
    )

    # retrieve convo history
    history = conversation_memory.get(memory_key,[])

    # generating NPC response
    npc_response = generate_groq_response(
        character = character,
        user_message = request.message,
        model = request.model,
        history = history
    )

    # saving user message
    history.append(
        HumanMessage(content=request.message)
    )

    # saving AI response as assistant message
    history.append(
        AIMessage(content = npc_response.model_dump_json())
    )

    # keeping recent convo only
    conversation_memory[memory_key] = history[-10:]

    return npc_response

# RESET CHARACTER CONVERSATION
@app.delete("/reset/{session_id}/{character}")
def reset_conversation(session_id : str, character : str):
    memory_key = (
        session_id,
        character.lower()
    )
    conversation_memory.pop(memory_key,None)

    return {
        "message" : "Conversation reset successfully",
        "character" : character
    }

# GET AVAILABLE CHARACTERS
@app.get("/characters")
def get_characters():
    return {
        "characters" : list(
            character.capitalize()
            for character in CHARACTERS
        )
    }