from dotenv import load_dotenv
from google import genai
from google.genai import types
import time
import json
import threading
import os
import re
import sqlite3
import pprint
import base64
import markdown
import time
import google.genai.errors
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class Chat:
    def __init__(
        self, input_token_limit, output_token_limit, context_window_limit, history=[]
    ):
        self.input_token_limit = input_token_limit
        self.output_token_limit = output_token_limit
        self.context_window_limit = context_window_limit
        self.chat_history = history
        self.chat_instruction = ""
        self.started = False

    def _update_chat_history(self, prompt, output):

        if not self._is_list_of_parts(prompt):
            prompt = [types.Part.from_text(text=prompt)]
        if not self._is_list_of_parts(output):
            output = [types.Part.from_text(text=output)]

        self.chat_history.append(("user", prompt))
        self.chat_history.append(("assistant", output))

    def _update_chat_instruction(self, instruction):
        if not self._is_list_of_parts(instruction):
            instruction = [types.Part.from_text(text=instruction)]

        self.chat_instruction = instruction

    def _pop_convo(self):
        if len(self.chat_history) < 2:
            print("No more conversation to pop.")
            return

        self.chat_history.pop()
        self.chat_history.pop()

    def _is_list_of_parts(self, obj):
        return isinstance(obj, list) and all(
            isinstance(item, types.Part) for item in obj
        )


class AIUtils:

    def __init__(self, model_name="gemini-3.5-flash-lite"):

        self.client, self.model = self._init_gemini()
        self.input_token_limit = self.model.input_token_limit
        self.output_token_limit = self.model.output_token_limit
        self.context_window_limit = self.input_token_limit + self.output_token_limit
        self.start_time = 0
        self.waiting_time = 0
        self.started = False
        self.chat = Chat(
            self.input_token_limit,
            self.output_token_limit,
            self.context_window_limit,
        )
        self.api_key_lock = threading.Lock()

        self.sleep_time_between_request_change = 5

    def _init_gemini(self, name="gemini-3.5-flash-lite", api_key_name="GEMINI_KEY1"):
        load_dotenv()
        API_KEY = os.getenv(api_key_name)

        client = genai.Client(api_key=API_KEY)

        model_name = name
        models_list = client.models.list(config={"page_size": 5})
        model = None
        for model1 in models_list:
            if model1.name == "models/" + model_name:
                model = model1

        return client, model

    def _start_timer(self):  # start the timer
        self.start_time = time.time()

    def _get_time(self):  # get the time since the timer started
        return time.time() - self.start_time

    def _estimate_image_token_cost(self, image_data, mime_type):
        # You need to know the image size (width, height)
        from PIL import Image
        import io

        try:
            img = Image.open(io.BytesIO(image_data))
            width, height = img.size
            if width <= 384 and height <= 384:
                return 258
            # For larger images, estimate tiles (each 768x768)
            tiles_w = (width + 767) // 768
            tiles_h = (height + 767) // 768
            return tiles_w * tiles_h * 258
        except Exception:
            # Fallback: assume 258 tokens
            return 258

    def _get_token_count(self, prompt):
        text = ""
        image_token_cost = 0
        for part in prompt:
            if hasattr(part, "text") and part.text:
                text += part.text + " "
            elif hasattr(part, "inline_data") and hasattr(part.inline_data, "data"):
                # Estimate image token cost
                image_token_cost += self._estimate_image_token_cost(
                    part.inline_data.data, part.inline_data.mime_type
                )

        token_text = str(
            self.client.models.count_tokens(model=self.model.name, contents=text)
        ).split(" ")

        token = None
        for item in token_text:
            if item.startswith("total_tokens="):
                token = int(item.split("=")[1])
                break

        return token + image_token_cost

    def _check_for_exceptions(
        self, prompt
    ):  # checks for possible exceptions and fixes them BEFORE using the api

        if self._get_token_count(prompt) >= self.input_token_limit:
            print("Input window is full, please enter a shorter text.")
            return True

        return False

    def _fix_exceptions(self, e):  # fixes unforseen exceptions

        if not hasattr(e, "code"):
            print(f"An error occurred: {e}")
            return False  # failsafe

        # rpd_exceeded = False

        if self.waiting_time == 0:
            current_time = int(self._get_time() % 60)
            self.waiting_time = current_time
        else:
            current_time = 60 - self.waiting_time
            self.waiting_time = 0

        if e.code == 429:

            error = json.loads(e.response.text)
            retry_delay = None
            for detail in error["error"].get("details", []):
                if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                    retry_delay = detail.get("retryDelay")
                    break
            try:
                print(f"Full error info: {error}")
                retry_delay = int(retry_delay[: retry_delay.rindex("s")])
            except Exception:
                retry_delay = 60

            print(f"Resource exhausted, please wait {retry_delay} seconds to continue")
            time.sleep(retry_delay)
            return True  # retry the function

        if e.code == 503:
            print(f"An error occurred: {e}")
            # print(
            #    f"Resource exhausted, please wait {60 - current_time} seconds to continue"
            # )
            # time.sleep(60 - current_time)
            return False  # retry the function

        else:
            print(f"An error occurred: {e}")
            return False  # failsafe

    def _get_config(
        self, instruction, schema=None, temperature=0.7, top_k=40, top_p=0.9
    ):
        # Create configuration with system instruction
        generate_content_config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_output_tokens=self.output_token_limit,
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_HARASSMENT",
                    threshold="BLOCK_NONE",  # Block none
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_HATE_SPEECH",
                    threshold="BLOCK_NONE",  # Block none
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    threshold="BLOCK_NONE",  # Block none
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_NONE",  # Block none
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_CIVIC_INTEGRITY",
                    threshold="BLOCK_NONE",  # Block none
                ),
            ],
            response_mime_type="application/json",
            system_instruction=[
                types.Part.from_text(
                    text=instruction,
                ),
            ],
            response_schema=schema,
        )

        return generate_content_config

    def _get_response(self, prompt, config, client=None, model=None):
        if client is None:
            client = self.client
        if model is None:
            model = self.model
        try:

            if self.start_time == 0:
                self._start_timer()

            response = client.models.generate_content(
                model=model.name,
                contents=prompt,
                config=config,
            )

        except Exception as e:
            print(f"An error occurred: {e}")
            if self._fix_exceptions(e):
                return self._get_response(prompt, config)

            return None

        if response is None:
            print("Response is None, please try again.")
            return ""

        return response

    def _check_context_window_limit(self, prompt, chat):

        total_tokens = self._get_token_count(prompt) + chat.output_token_limit

        if total_tokens > chat.context_window_limit:
            return True

        return False

    def _shrink_chat_history(self, chat, prompt, instruction):
        print("Shrinking chat history to fit in context window...")
        current_token = self._get_token_count(prompt + instruction)

        while current_token >= (chat.input_token_limit * 0.8):
            chat._pop_convo()
            current_token = self._get_token_count(
                chat._get_chat_history() + prompt + instruction
            )

    def _ask_and_check(
        self,
        prompt,
        chat,
        client=None,
        model=None,
        build_type=None,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        outputs_type=None,
        extra_feedback=None,
        generic_parameter=None,
    ):
        if client is None:
            client = self.client
        if model is None:
            model = self.model

        print("build_type:" + str(build_type))
        feedback = None
        score = 0
        attempt = 0
        response = None

        if extra_feedback:
            feedback = extra_feedback

        while score < 0.7 and attempt < 3:
            new_response = self._ask(
                prompt=prompt,
                chat=chat,
                build_type=build_type,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                generic_parameter=generic_parameter,
                feedback=feedback,
            )

            outputs = self._get_outputs(
                outputs_type=outputs_type, response=new_response
            )

            if new_response is None:
                print("No response from AI.")
                return None

            new_score, feedback = self._agent_check(
                chat=chat,
                outputs=outputs,
            )

            if new_score > score:
                score = new_score
                response = new_response

            attempt += 1
            print("succession score:" + str(score) + " attempt:" + str(attempt))
        return response

    def _ask(
        self,
        prompt,
        chat,
        client=None,
        model=None,
        build_type=None,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        generic_parameter=None,
        feedback=None,
    ):

        if client is None:
            client = self.client
        if model is None:
            model = self.model

        print("build_type:" + str(build_type))
        print("Asking AI...")
        instruction, schema = self._get_build(
            build_type=build_type,
            generic_parameter=generic_parameter,
            feedback=feedback,
        )

        if self._check_for_exceptions(prompt):
            return ""

        response = ""

        config = self._get_config(
            instruction=instruction,
            schema=schema,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        prompt_parts = []
        for role, parts in chat.chat_history:
            prompt_parts.extend(parts)

        prompt_parts.extend(prompt)

        exceed = self._check_context_window_limit(prompt_parts, chat)
        try:
            if not exceed:
                response = self._get_response(
                    prompt_parts, config, client=client, model=model
                )
            else:
                self._shrink_chat_history(chat, prompt, instruction)

                response = self._get_response(
                    prompt_parts, config, client=client, model=model
                )

        except Exception as e:
            print(e)
            return None

        if response and hasattr(response, "parsed"):

            chat._update_chat_history(prompt, [self.to_gemini_text(response.parsed)])
            chat._update_chat_instruction([self.to_gemini_text(instruction)])
            print("Received response from AI.")
            return response.parsed

    def _get_build(
        self,
        build_type,
        generic_parameter=None,
        feedback=None,
    ):

        instruction = None
        schema = None

        if build_type == "agent_check":
            feed_back = generic_parameter

            instruction = f"""
            You are an expert AI agent evaluator. Based on the system instruction, chat history, and outputs provided, you need to evaluate the performance of the AI agent.
            Please provide a score between 0 and 1, where 1 indicates excellent performance and 0 indicates poor performance. 
            Additionally, provide constructive feedback on how the AI agent can improve its performance.

            Use score and feed_back as the keys in your response JSON.
            """

            if feed_back:
                instruction += f"""
                Here is some additional feedback(s) to consider from the previous response: {feed_back}
                """
            schema = {
                "type": "object",
                "properties": {
                    "score": {
                        "type": "number",
                    },
                    "feed_back": {"type": "string"},
                },
                "required": ["score", "feed_back"],
            }
        elif build_type == "convert_to_algorithm":
            md_format_explainer = """
                You can use markdown format inside the plain string, when necessary. Make sure not to generate whole stringf in markdown format, just the parts inside; when necessary. Here are some fewshot string examples where both plain text and markdown format are used together:
                
                Example 1:

                "To create a function f(x) such that: $E = mc^2$"

                Example 2:

                "To create a function f(x) such that:
                $$
                E = mc^2
                $$"
                

                Example 3:

                "To create a function f(x) such that:

                ```python
                def f(x):
                    return x**2
                ```"

                ## Example 4:

                | Variable | Meaning      |
                |----------|-------------|
                | E        | Energy      |
                | m        | Mass        |
                | c        | Speed of light |

                Example 5:
                ![Einstein](https://upload.wikimedia.org/wikipedia/commons/d/d3/Albert_Einstein_Head.jpg)
            """
            md_format_explainer1 = "You can use markdown format inside the plain string, when necessary. Make sure not to generate whole stringf in markdown format, just the parts inside; when necessary."

            instruction = f"""
                You are an expert AI image to algorithms converter. 
                Convert the following image(s) into an algorithm. Ensure that the algorithm maintains clarity and logical flow. Ensure that no data from the image is lost during the process. 
                The algorithm should be in the following format:
                1. Dummy_Purpose: Brief addressing of what the algorithm aims to achieve. Explain it as if the reader is 5 years old. Make sure not to use any technical jargons or not widely known terms here. Use analogies if necessary.
                2. Purpose: Detailed addressing of what the algorithm aims to achieve. Explain it in a very clear, straightforward, uncomplicated manner. Write it more machine like. E.g. do not start with "The algorithm's purpose is to...". It should sound like an objective. Just like a definition of a coding algorithm.
                3. Domain: Explanation of the terminology and context relevant to the algorithm. Make sure to use newlines to separate different definitions.
                4. Instructions: Step-by-step instructions to complete the purpose of the algorithm.
                5. Example: An example that applies the algorithm to solve a problem. Make sure that this is not an analogy and directly relates to the topic. Make sure it follows the instruction steps. Don't hesitate to write equations and symbols, when necessary. Make sure to seperate different steps with newlines.
                
                
                
                Make sure not to miss any important information when converting the image.
                Use purpose, domain, instructions, and example as the keys in your response JSON.
            """
            schema = {
                "type": "object",
                "properties": {
                    "dummy_purpose": {
                        "type": "string",
                    },
                    "purpose": {
                        "type": "string",
                    },
                    "domain": {
                        "type": "string",
                    },
                    "instructions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "example": {"type": "string"},
                },
                "required": [
                    "dummy_purpose",
                    "purpose",
                    "domain",
                    "instructions",
                    "example",
                ],
            }
        elif build_type == "merge_algorithms":
            md_format_explainer = """
                You can use markdown format inside the plain string, when necessary. Make sure not to generate whole stringf in markdown format, just the parts inside; when necessary. Here are some fewshot string examples where both plain text and markdown format are used together:
                
                Example 1:

                "To create a function f(x) such that: $E = mc^2$"

                Example 2:

                "To create a function f(x) such that:
                $$
                E = mc^2
                $$"
                

                Example 3:

                "To create a function f(x) such that:

                ```python
                def f(x):
                    return x**2
                ```"

                ## Example 4:

                | Variable | Meaning      |
                |----------|-------------|
                | E        | Energy      |
                | m        | Mass        |
                | c        | Speed of light |

                ---

                Example 5:
                ![Einstein](https://upload.wikimedia.org/wikipedia/commons/d/d3/Albert_Einstein_Head.jpg)
            """
            instruction = f"""
                You are an expert AI algorithms merger. 
                Merge the following algorithms into a single coherent algorithm. Ensure that the merged algorithm maintains clarity and logical flow. Ensure that no data from no algorithms is lost during the merging process. 
                The merged algorithm should be in the following format:
                1. Dummy_Purpose: Brief addressing of what the algorithm aims to achieve. Explain it as if the reader is 5 years old. Make sure not to use any technical jargons or not widely known terms here. Use analogies if necessary.
                2. Purpose: Detailed addressing of what the algorithm aims to achieve. Explain it in a very clear, straightforward, uncomplicated manner. Write it more machine like. E.g. do not start with "The algorithm's purpose is to...". It should sound like an objective. Just like a definition of a coding algorithm.
                3. Domain: Explanation of the terminology and context relevant to the algorithm. Make sure to use newlines to separate different definitions.
                4. Instructions: Step-by-step instructions to complete the purpose of the algorithm.
                5. Example: A real world example illustrating how the algorithm can be applied. Make sure it follows the instruction steps. Don't hesitate to write equations and symbols, when necessary. Make sure to seperate different steps with newlines.

                For Purpose, Domain, Instructions, and Example sections; {md_format_explainer}
                Make sure not to miss any important information when merging the algorithms.
                Use purpose, domain, instructions, and example as the keys in your response JSON.
            """

            schema = {
                "type": "object",
                "properties": {
                    "dummy_purpose": {
                        "type": "string",
                    },
                    "purpose": {
                        "type": "string",
                    },
                    "domain": {
                        "type": "string",
                    },
                    "instructions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "example": {"type": "string"},
                },
                "required": [
                    "dummy_purpose",
                    "purpose",
                    "domain",
                    "instructions",
                    "example",
                ],
            }
        elif build_type == "find_relation":
            max_items = generic_parameter
            instruction = f"""
                Given a list of algorithms that are under the same conceptual domain, evaluate how closely each algorithms is related to the next one in the list without disregarding the fact that they belong to the same domain. Which can cause false sense of similarity. 
                Return a relation score array with values between 0 and 1 for each adjacent pair, where:
                - 1 means the two purposes are highly related,
                - 0 means they are not related at all.

                There is {max_items+1} algorithms in total, so you need to return {max_items} scores.

                Example:
                For algorithms = [Algorithm1, Algorithm2, Algorithm3], return [score1, score2], where:
                - score1 is the relation between Algorithm1 and Algorithm2,
                - score2 is the relation between Algorithm2 and Algorithm3.

                Use relation_score_array as the key in your response JSON. 
            """

            if feedback:
                instruction += f"""
                Here is some additional feedback(s) to consider from the previous response: {feedback}
                """

            schema = {
                "type": "object",
                "properties": {
                    "relation_score_array": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0, "maximum": 1},
                        "minItems": max_items,
                        "maxItems": max_items,
                    },
                },
                "required": ["relation_score_array"],
            }

        elif build_type == "get_sequence_diagram_code":
            instruction = f"""
                You are an expert AI sequence diagram code generator. Based on the user input provided, you need to convert the input into a sequence diagram in Mermaid syntax.
                The input is an XML of a scenario diagram and here are the rules to understand it:
                    Rectangles are scenarios, 

                    Circles are triggers that add new functionalities to the following scenarios 

                    Ellipses are the application’s buttons 

                    Arrows without a comment are normal scenario flow 

                    Arrows with comments conditional scenario flow.
                Make sure to include all necessary components and interactions in the sequence diagram.
                Use mermaid_syntax as the key in your response JSON.
            """
            schema = {
                "type": "object",
                "properties": {
                    "mermaid_syntax": {
                        "type": "string",
                    },
                },
                "required": ["mermaid_syntax"],
            }

        elif build_type == "get_state_machine_diagram_code":
            instruction = """
                You are an expert AI state machine diagram code generator. Based on the user input provided, you need to convert the input into a state machine diagram in Mermaid syntax.
                Make sure not to cause any syntax errors in the mermaid syntax.
                The input is an XML of a scenario diagram and here are the rules to understand it:
                "
                    Rectangles are scenarios, 

                    Circles are triggers that add new functionalities to the following scenarios 

                    Ellipses are the application’s buttons 

                    Arrows without a comment are normal scenario flow 

                    Arrows with comments conditional scenario flow.
                "

                Here are the state machine diagram rules:

                Mermaid State Diagram Syntax Rules

                -   Start a diagram with stateDiagram-v2.
                -   Define states by writing their names on separate lines.
                -   Use [*] to denote start and end states.
                -   Transitions use the syntax: State1 --> State2: label.
                -   Use State {} block to define composite/nested states.
                -   Choice states can be written as: stateChoice <choice>.
                -   Comments start with %%.
                -   Use note left of State or note right of State for notes.

                Make sure to include all necessary components and interactions in the state machine diagram.
                Use mermaid_syntax as the key in your response JSON.
            """
            schema = {
                "type": "object",
                "properties": {
                    "mermaid_syntax": {
                        "type": "string",
                    },
                },
                "required": ["mermaid_syntax"],
            }

        elif build_type == "get_activity_diagram_code":
            instruction = f"""
                You are an expert AI activity diagram code generator. Based on the user input provided, you need to convert the input into an activity diagram in Mermaid syntax.
                The input is an XML of a scenario diagram and here are the rules to understand it:
                "
                    Rectangles are scenarios, 

                    Circles are triggers that add new functionalities to the following scenarios 

                    Ellipses are the application’s buttons 

                    Arrows without a comment are normal scenario flow 

                    Arrows with comments conditional scenario flow.
                "

                Here are the activit diagram rules:
                    ===========================================
                    UML ACTIVITY DIAGRAM – RULES & PRINCIPLES
                    ===========================================

                    1. PURPOSE
                    - Models workflows, algorithms, business processes.
                    - Shows control flow and sometimes data flow.
                    - Focuses on actions and decisions, not system structure.

                    2. BASIC ELEMENTS
                    -------------------------------------------
                    2.1 Initial Node
                    - A filled black circle.
                    - Only one allowed per diagram.
                    - Represents the start of the workflow.

                    2.2 Final Node
                    Two types:
                    - Activity Final (filled circle with border): stops the entire activity.
                    - Flow Final (circle with “X”): stops only that branch.

                    2.3 Activity / Action Nodes
                    - Rounded rectangles.
                    - Use action verbs: "Verify Login", "Display Menu".

                    2.4 Control Flow Arrows
                    - Solid lines with arrowheads.
                    - Show the order of execution.
                    - Only one direction; no bidirectional flows.

                    2.5 Decision Node
                    - Diamond shape.
                    - Must have:
                    - 1 incoming edge
                    - 2+ outgoing edges
                    - Guards [condition] on each outgoing edge

                    2.6 Merge Node
                    - Diamond shape.
                    - Opposite of a decision.
                    - Multiple incoming, one outgoing.
                    - No guards.

                    2.7 Fork Node
                    - A thick horizontal or vertical bar.
                    - One incoming, multiple outgoing flows.
                    - Creates parallel execution.

                    2.8 Join Node
                    - Same symbol as Fork.
                    - Multiple incoming, one outgoing.
                    - Synchronizes parallel branches.

                    2.9 Swimlanes (optional)
                    - Vertical or horizontal partitions.
                    - Represent responsibility (e.g., User, System).

                    3. RULES OF ACTIVITY DIAGRAMS
                    -------------------------------------------
                    - Must start with an Initial Node.
                    - Actions must connect via control flows.
                    - Guards must be mutually exclusive.
                    - Forks create parallelism; Joins merge the same parallel threads.
                    - Avoid cycles unless modeling loops intentionally.
                    - You may use decision + merge to implement loops.

                    4. COMMON MISTAKES TO AVOID
                    -------------------------------------------
                    - Missing guards on decision nodes.
                    - Using arrows with double directions (not allowed).
                    - Mixing join/fork semantics incorrectly.
                    - Ending activity without a Final Node (poor practice).
                    - Turning it into a flowchart (too detailed).



                
                Make sure to include all necessary components and interactions in the activity diagram.
                Use mermaid_syntax as the key in your response JSON.
            """
            schema = {
                "type": "object",
                "properties": {
                    "mermaid_syntax": {
                        "type": "string",
                    },
                },
                "required": ["mermaid_syntax"],
            }

        elif build_type == "solve_problem":
            md_format_explainer = """
                You can use markdown format inside the plain string, when necessary. Make sure not to generate whole stringf in markdown format, just the parts inside; when necessary. Here are some fewshot string examples where both plain text and markdown format are used together:
                
                Example 1:

                "To create a function f(x) such that: $E = mc^2$"

                Example 2:

                "To create a function f(x) such that:
                $$
                E = mc^2
                $$"
                

                Example 3:

                "To create a function f(x) such that:

                ```python
                def f(x):
                    return x**2
                ```"

                ## Example 4:

                | Variable | Meaning      |
                |----------|-------------|
                | E        | Energy      |
                | m        | Mass        |
                | c        | Speed of light |

                ---

                Example 5:
                ![Einstein](https://upload.wikimedia.org/wikipedia/commons/d/d3/Albert_Einstein_Head.jpg)
            """
            instruction = f"""
                You are an expert AI network course problem solver.
                Solve the following problem in a step-by-step manner like a pseudo algorithm. Ensure that the solution maintains clarity and logical flow. Ensure that no data from the problem is lost during the process.
                The solution should be in the following format:
                1. question: The original problem statement(s) in the image.
                2. names_of_algorithms: names of the algorithms used (if any). Leave empty if no specific algorithm is used.
                3. solution: solution of the problem(s).

                Use md format wherever necessary in the question and solution sections; {md_format_explainer}
                Use question, names_of_algorithms, and solution as the keys in your response JSON.
            """

            schema = {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                    },
                    "names_of_algorithms": {
                        "type": "string",
                    },
                    "solution": {
                        "type": "string",
                    },
                },
                "required": [
                    "question",
                    "names_of_algorithms",
                    "solution",
                ],
            }

        elif "solve_italian":
            md_format_explainer = """
                You can use markdown format inside the plain string, when necessary. Make sure not to generate whole stringf in markdown format, just the parts inside; when necessary. Here are some fewshot string examples where both plain text and markdown format are used together:
                
                Example 1:

                "To create a function f(x) such that: $E = mc^2$"

                Example 2:

                "To create a function f(x) such that:
                $$
                E = mc^2
                $$"
                

                Example 3:

                "To create a function f(x) such that:

                ```python
                def f(x):
                    return x**2
                ```"

                ## Example 4:

                | Variable | Meaning      |
                |----------|-------------|
                | E        | Energy      |
                | m        | Mass        |
                | c        | Speed of light |

                ---

                Example 5:
                ![Einstein](https://upload.wikimedia.org/wikipedia/commons/d/d3/Albert_Einstein_Head.jpg)
            """
            instruction = f"""
                You are an expert AI italian question solver.
                Solve the itlaian language problems. Explain the logic behind them in english. Give short definitions of all the italian words in the questions in english.
                Solutions should be in the following format:
                1. question: The original italian language question.
                2. solution: Solved version of the question. and the logic behind it in english.
                3. definitions: definitions of all the italian words in the question, in english.

                Use md format wherever necessary. Md fomat explained:\n {md_format_explainer}
                Use solutions as the key in your response JSON.
            """

            schema = {
                "type": "object",
                "properties": {
                    "questions": {"type": "string"},
                    "solutions": {"type": "string"},
                    "definitions": {"type": "string"},
                },
                "required": ["questions", "solutions", "definitions"],
            }

        return instruction, schema

    def _start(self):
        self.started = True
        self._start_timer()

    def _agent_check(
        self,
        chat,
        outputs=None,
    ):

        chat_history = []
        for role, parts in chat.chat_history:
            chat_history.extend(parts)

        customized_prompt = []
        string1 = "The system instruction for the earliest:"
        string2 = "The chat history:"
        string3 = "The outputs that are produced based on the earliest response:"
        customized_prompt.append(self.to_gemini_text(obj=string1))
        customized_prompt.extend(chat.chat_instruction)
        customized_prompt.append(self.to_gemini_text(obj=string2))
        customized_prompt.extend(chat_history)
        if outputs:
            customized_prompt.append(self.to_gemini_text(obj=string3))
            customized_prompt.extend(outputs)

        response = self._ask(
            prompt=customized_prompt,
            chat=chat,
            build_type="agent_check",
            temperature=0.6,
            top_p=0.8,
            top_k=40,
        )

        if not response:
            print("No response from agent check.")
            return 0, ""

        return response["score"], response["feed_back"]

    def _get_new_chat(self):
        return Chat(
            self.input_token_limit,
            self.output_token_limit,
            self.context_window_limit,
        )

    def group_images(self, image_paths1, image_per_group_limit=10):

        embeddings = []
        partss = []

        limit = 6
        image_paths = []

        folder_length = len(image_paths1)

        for i in range(0, folder_length):
            image_paths.append(image_paths1[i])
            limit -= 1
            if limit > 0 and i < folder_length - 1:
                continue
            limit = 6

            for image_path in image_paths:
                partss.append([self.to_gemini_image(image_path)])

            for parts in partss:
                if not parts:
                    print(parts)
                    print("-" * 50)
                    print(partss)
                    exit(1)
            result = (
                self.client.models.embed_content(
                    model="gemini-embedding-2",
                    contents=[types.Content(parts=parts) for parts in partss],
                ),
            )

            image_paths = []
            partss = []

            values = [embedding.values for embedding in result[0].embeddings]
            embeddings += values

            if embeddings is None or len(embeddings) == 0:
                print(f"Skipping {image_paths} due to embedding error.")
                continue

        df = pd.DataFrame(
            cosine_similarity([embeddings[i] for i in range(len(embeddings))]),
            index=image_paths1,
            columns=image_paths1,
        )

        groups = []
        group = [df.index[0]]

        for i in range(0, len(df) - 1):
            if df.iloc[i, i + 1] >= 0.8:
                group.append(df.index[i + 1])
            else:
                groups.append(group)
                group = [df.index[i + 1]]

        if group:
            groups.append(group)

        return groups

    def get_algorithms(self, folder_name, mode=0):

        images_folder = f"images/{folder_name}"

        def extract_page_number(filename):
            match = re.search(r"page_(\d+)", filename)
            return int(match.group(1)) if match else float("inf")

        image_files = [
            os.path.join(images_folder, f)
            for f in sorted(os.listdir(images_folder), key=extract_page_number)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]

        grouped_images = self.group_images(image_files)

        total_output_token_count = 0
        algorithms = []
        base_lru = []
        thread_amount = self._fill_lru_stack(base_lru, len(grouped_images), 3)

        print(thread_amount)
        for i in range(0, len(grouped_images), thread_amount):
            thread_algorithms = [[] for _ in range(thread_amount)]
            threads_batch = []
            lru_stack = base_lru.copy()

            for i1 in range(thread_amount):
                image = grouped_images[i + i1] if i + i1 < len(grouped_images) else None
                if image is not None:
                    if mode == 0:
                        t = threading.Thread(
                            target=self._image_to_algorithm,
                            args=(
                                image,
                                thread_algorithms[i1],
                                f"GEMINI_KEY{i1+1}",
                                lru_stack,
                            ),
                        )
                    elif mode == 1:
                        t = threading.Thread(
                            target=self._image_to_algorithm_1,
                            args=(
                                image,
                                thread_algorithms[i1],
                                f"GEMINI_KEY{i1+1}",
                                lru_stack,
                            ),
                        )
                    elif mode == 2:
                        t = threading.Thread(
                            target=self._image_to_algorithm_2,
                            args=(
                                image,
                                thread_algorithms[i1],
                                f"GEMINI_KEY{i1+1}",
                                lru_stack,
                            ),
                        )
                    threads_batch.append(t)

            for t in threads_batch:
                t.start()
                print("started: " + t.getName())
            # Wait for all threads in the batch to finish
            for t in threads_batch:
                t.join()
                name = t.getName()
                print("joined: " + name)

            for i in range(len(thread_algorithms)):
                if thread_algorithms[i]:
                    algorithms.extend(thread_algorithms[i])
                    print("complete " + str(i + 1))

            thread_algorithms.clear()
            threads_batch.clear()

        if mode == 0:
            self._save_algorithms(algorithms, folder_name)
        elif mode == 1:
            self._save_algorithms_1(algorithms, folder_name)
        elif mode == 2:
            self._save_algorithms_2(algorithms, folder_name)
        exit(0)
        #
        #
        #
        #
        #
        prompt = [self.to_gemini_text(algorithms[i][4]) for i in range(len(algorithms))]
        temperature = 0
        top_p = 0
        top_k = 1
        extra_feedback = None
        while True:

            response = self._ask_and_check(
                prompt=prompt,
                chat=self._get_new_chat(),
                build_type="find_relation",
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                generic_parameter=len(algorithms) - 1,
            )

            if (
                response is not None
                and isinstance(response, dict)
                and "relation_score_array" in response
                and len(response["relation_score_array"]) == len(algorithms) - 1
            ):
                break

            print("[DEBUG] Retrying find_relation...")

        print(response["relation_score_array"])
        relation_array = response["relation_score_array"]
        index = 0

        while index < len(relation_array):

            if relation_array[index] < 0.5:
                index += 1
            else:
                max_index = self._get_max_acceptable_index(
                    algorithms=algorithms[index:], chat=self._get_new_chat()
                )
                index2 = index
                while (
                    index2 + 1 < len(relation_array)
                    and index2 - index < max_index
                    and relation_array[index2] >= 0.85
                ):
                    index2 += 1

                merge_prompt = []
                for i in range(index, index2 + 2):
                    merge_prompt.append(
                        self.to_gemini_text(
                            {
                                "dummy_purpose": algorithms[i][1],
                                "purpose": algorithms[i][2],
                                "domain": algorithms[i][3],
                                "instructions": algorithms[i][4],
                                "example": algorithms[i][5],
                            }
                        )
                    )

                temperature = 0
                top_p = 0
                top_k = 1
                merge_response = None

                while True:
                    merge_response = self._ask(
                        prompt=merge_prompt,
                        chat=self._get_new_chat(),
                        build_type="merge_algorithms",
                    )
                    temperature = temperature * 0.8
                    top_p = top_p * 0.8
                    top_k = int(top_k * 0.8)

                    if (
                        merge_response is not None
                        and isinstance(merge_response, dict)
                        and "dummy_purpose" in merge_response
                        and "purpose" in merge_response
                        and "domain" in merge_response
                        and "instructions" in merge_response
                        and "example" in merge_response
                    ):
                        break

                    print("[DEBUG] Retrying merge_algorithms...")

                try:
                    merged_images = [
                        img
                        for images in algorithms[index : index2 + 2]
                        for img in images[0]
                    ]
                    algorithms[index] = (
                        merged_images,
                        merge_response["dummy_purpose"],
                        merge_response["purpose"],
                        merge_response["domain"],
                        merge_response["instructions"],
                        merge_response["example"],
                    )
                    algorithms = algorithms[: index + 1] + (
                        algorithms[index2 + 2 :] if index2 + 2 < len(algorithms) else []
                    )
                    relation_array = relation_array[:index] + (
                        relation_array[index2 + 1 :]
                        if index2 + 1 < len(relation_array)
                        else []
                    )
                except Exception:
                    print(
                        f"[DEBUG] Skipping merge: algorithms_array={algorithms_array}, len(algorithms)={len(algorithms)}"
                    )
                    break

                index = index2 + 1

        self._save_algorithms(algorithms, folder_name)

    def to_gemini_text(self, obj):
        """
        Converts any Python object to a string suitable for types.Part.from_text.
        - dict/list: JSON string
        - str: as is
        - int/float/bool/None: str()
        """
        import json

        string = ""
        if isinstance(obj, (dict, list)):
            string = json.dumps(obj, ensure_ascii=False)
        elif isinstance(obj, str):
            string = obj
        elif obj is None:
            string = ""

        return types.Part.from_text(text=string)

    def to_gemini_image(self, image_path):
        """Converts an image file to types.Part with appropriate mime type."""
        import os

        mime_type = "image/jpeg"
        if image_path.lower().endswith(".png"):
            mime_type = "image/png"
        elif image_path.lower().endswith(".webp"):
            mime_type = "image/webp"

        try:
            with open(image_path, "rb") as f:
                image_data = f.read()
        except Exception as e:
            print(f"Error reading image file: {e}")
            return None

        return types.Part.from_bytes(data=image_data, mime_type=mime_type)

    def _save_algorithms(self, algorithms, folder_name):
        def encode_image(image_paths):
            # Use a flex container for side-by-side images that wrap to new rows
            img_tags = '<div class="image-row">'
            for image_path in image_paths:
                try:
                    with open(image_path, "rb") as img_file:
                        img_data = img_file.read()
                        ext = image_path.split(".")[-1].lower()
                        mime = "png" if ext == "png" else "jpeg"
                        img_base64 = base64.b64encode(img_data).decode("utf-8")
                        img_tags += f'<img src="data:image/{mime};base64,{img_base64}" alt="Algorithm Image" class="algorithm-img"/>'
                except Exception:
                    img_tags += "<!-- Image could not be loaded -->\n"
            img_tags += "</div>\n"
            return img_tags

        # ...existing code...
        pages = []
        for algorithm in algorithms:
            img_tag = encode_image(algorithm[0])
            dummy_purpose = algorithm[1]
            purpose = algorithm[2]
            domain = algorithm[3]
            instructions = algorithm[4]
            example = algorithm[5]

            domain_html = ""
            for line in domain.split("\n"):
                line = line.strip()
                if line:
                    if ":" in line:
                        term, definition = line.split(":", 1)
                        domain_html += f"<li><span class='domain-term'>{term.strip()}:</span>{definition.strip()}</li>\n"
                    else:
                        domain_html += f"<li>{line}</li>\n"

            instructions_html = ""
            for i, instruction in enumerate(instructions):
                instructions_html += f"<div class='step'><span class='step-title'>Step {i+1}:</span> {instruction}</div>\n"

            domain_html = self._turn_parts_to_markdown(domain_html)
            purpose = self._turn_parts_to_markdown(purpose)
            instructions_html = self._turn_parts_to_markdown(instructions_html)
            example = self._turn_parts_to_markdown(example)

            page_html = f"""
            <div class="algorithm-page" style="display:none;">
                {img_tag}
                <h1> Dummy Purpose</h1>
                <blockquote>{dummy_purpose}</blockquote>
                <hr>
                <h2> Domain</h2>
                <ul>
                    {domain_html}
                </ul>
                <hr>
                <h2 class='purpose-title'> Purpose</h2>
                <blockquote>{purpose}</blockquote>
                <hr>
                <h2 class='instructions-title'> Instructions</h2>
                <div class='instructions'>
                    {instructions_html}
                </div>
                <hr>
                <h2 class='example-title'>💡 Example</h2>
                <div class='example-block'>{example}</div>
            </div>
            """
            pages.append(page_html)

        self._write_html_file(folder_name, pages)

    def _write_html_file(self, folder_name, pages):

        with open(f"algorithms/{folder_name}.html", "w", encoding="utf-8") as f:
            f.write("""<!DOCTYPE html>
                <html lang="en">
                <head>
                    <meta charset="UTF-8">
                    <title>Algorithm Description - {folder_name}</title>
                    <style>
                        body {
                            font-family: 'Fira Mono', 'Consolas', 'Menlo', 'Monaco', 'Courier New', monospace;
                            background: #282C34;
                            color: #ABB2BF;
                            margin: 40px;
                            line-height: 1.7;
                            font-size: 1.5em;
                        }
                        h1 {
                            color: #FF5555;
                            font-size: 3.3em;
                            border-bottom: 2px solid #FF5555;
                            padding-bottom: 0.2em;
                        }
                        h2 {
                            color: #61AFEF;
                            font-size: 2.25em;
                            margin-top: 2em;
                            border-bottom: 1px solid #61AFEF;
                            padding-bottom: 0.1em;
                        }
                        .instructions-title {
                            color: #39FF14 !important;
                            font-size: 2.25em;
                            margin-top: 2em;
                            border-bottom: 1px solid #39FF14 !important;
                            padding-bottom: 0.1em;
                        }
                        .example-title {
                            color: #FFB86C !important;
                            font-size: 2.25em;
                            margin-top: 2em;
                            border-bottom: 1px solid #FFB86C !important;
                            padding-bottom: 0.1em;
                        }
                        blockquote {
                            background: #21252B;
                            border-left: 5px solid #FF5555;
                            padding: 1em;
                            font-size: 1.725em;
                            color: #FF5555;
                            margin: 1em 0;
                            font-style: italic;
                        }
                        ul {
                            background: #21252B;
                            border-radius: 8px;
                            padding: 1em 2em;
                            color: #61AFEF;
                            font-size: 1.65em;
                        }
                        li {
                            margin-bottom: 0.5em;
                        }
                        .domain-term {
                            color: #FFB86C;
                            font-weight: bold;
                        }
                        .instructions {
                            background: #000000;
                            border-radius: 8px;
                            padding: 1em 2em;
                            margin-top: 1em;
                            color: #39FF14;
                            font-size: 1.65em;
                        }
                        .step {
                            margin-bottom: 1em;
                        }
                        .step-title {
                            color: #A074C4;
                            font-weight: bold;
                            font-size: 1.65em;
                        }
                        hr {
                            border: none;
                            border-top: 2px solid #44475A;
                            margin: 2em 0;
                        }
                        .example-block {
                            background: #21252B;
                            color: #FFB86C !important;
                            font-family: 'Fira Mono', 'Consolas', 'Menlo', 'Monaco', 'Courier New', monospace;
                            border-radius: 8px;
                            padding: 1em 2em;
                            margin-top: 1em;
                            font-size: 1.575em;
                            border-left: 5px solid #FFB86C;
                        }
                        img {
                            background: #21252B;
                            border-radius: 12px;
                            box-shadow: 0 2px 12px #222;
                            margin: 2em 0;
                            max-width: 35%;
                            height: auto;
                        }
                        .nav-btn {
                            background: #44475A;
                            color: #FFB86C;
                            border: none;
                            border-radius: 8px;
                            padding: 0.5em 1.5em;
                            font-size: 1.25em;
                            margin: 1em;
                            cursor: pointer;
                            transition: background 0.2s;
                        }
                        .nav-btn:hover {
                            background: #FFB86C;
                            color: #282C34;
                        }
                        .nav-container {
                            text-align: center;
                            margin-bottom: 2em;
                        }

                        .image-row {
                            display: flex;
                            flex-wrap: wrap;
                            justify-content: center;
                            gap: 2em;
                            margin-bottom: 2em;
                        }
                        .algorithm-img {
                            background: #21252B;
                            border-radius: 12px;
                            box-shadow: 0 2px 12px #222;
                            margin: 1em 0;
                            max-width: 35%;
                            height: auto;
                            flex: 0 1 11.5%;
                        }
                    </style>
                </head>
                <body>
                    <div class="nav-container">
                        <button class="nav-btn" onclick="prevAlgorithm()">&#8592; Previous</button>
                        <span id="page-indicator"></span>
                        <button class="nav-btn" onclick="nextAlgorithm()">Next &#8594;</button>
                    </div>
                """)
            for page in pages:
                f.write(page)
            f.write("""
                <script>
                    let currentPage = 0;
                    const pages = document.querySelectorAll('.algorithm-page');
                    const pageIndicator = document.getElementById('page-indicator');
                    function showPage(index) {
                        pages.forEach((page, i) => {
                            page.style.display = (i === index) ? 'block' : 'none';
                        });
                        pageIndicator.textContent = `Algorithm ${index + 1} of ${pages.length}`;
                    }
                    function prevAlgorithm() {
                        if (currentPage > 0) {
                            currentPage--;
                            showPage(currentPage);
                        }
                    }
                    function nextAlgorithm() {
                        if (currentPage < pages.length - 1) {
                            currentPage++;
                            showPage(currentPage);
                        }
                    }
                    // Show first page on load
                    showPage(currentPage);
                </script>
                </body>
                </html>
            """)

    def _save_algorithms_1(self, algorithms, folder_name):
        import base64

        def encode_image(image_paths):
            # Use a flex container for side-by-side images that wrap to new rows
            img_tags = '<div class="image-row">'
            for image_path in image_paths:
                try:
                    with open(image_path, "rb") as img_file:
                        img_data = img_file.read()
                        ext = image_path.split(".")[-1].lower()
                        mime = "png" if ext == "png" else "jpeg"
                        img_base64 = base64.b64encode(img_data).decode("utf-8")
                        img_tags += f'<img src="data:image/{mime};base64,{img_base64}" alt="Algorithm Image" class="algorithm-img"/>'
                except Exception:
                    img_tags += "<!-- Image could not be loaded -->\n"
            img_tags += "</div>\n"
            return img_tags

        pages = []
        for algorithm in algorithms:
            img_tag = encode_image(algorithm[0])
            question = str(algorithm[1])
            names_of_algorithms = str(algorithm[2])
            solution = str(algorithm[3])

            names_html = self._turn_parts_to_markdown(names_of_algorithms)
            question_html = self._turn_parts_to_markdown(question)
            solution_html = self._turn_parts_to_markdown(solution)

            page_html = f"""
            <div class="algorithm-page" style="display:none;">
                {img_tag}
                <h2>Question</h2>
                <blockquote>{question_html}</blockquote>
                <hr>
                <h2>Names of Algorithms</h2>
                {names_html}
                <hr>
                <h2 class='instructions-title'>Solution</h2>
                <div class='instructions'>
                    {solution_html}
                </div>
            </div>
            """
            pages.append(page_html)

        self._write_html_file(folder_name, pages)

    def _save_algorithms_2(self, algorithms, folder_name):
        def encode_image(image_paths):
            # Use a flex container for side-by-side images that wrap to new rows
            img_tags = '<div class="image-row">'
            for image_path in image_paths:
                try:
                    with open(image_path, "rb") as img_file:
                        img_data = img_file.read()
                        ext = image_path.split(".")[-1].lower()
                        mime = "png" if ext == "png" else "jpeg"
                        img_base64 = base64.b64encode(img_data).decode("utf-8")
                        img_tags += f'<img src="data:image/{mime};base64,{img_base64}" alt="Algorithm Image" class="algorithm-img"/>'
                except Exception:
                    img_tags += "<!-- Image could not be loaded -->\n"
            img_tags += "</div>\n"
            return img_tags

        # ...existing code...
        pages = []
        for algorithm in algorithms:
            img_tag = encode_image(algorithm[0])
            question = algorithm[1]
            solutions = algorithm[2]
            definition = algorithm[3]

            domain_html = self._turn_parts_to_markdown(domain_html)
            purpose = self._turn_parts_to_markdown(purpose)
            instructions_html = self._turn_parts_to_markdown(instructions_html)
            example = self._turn_parts_to_markdown(example)

            page_html = f"""
            <div class="algorithm-page" style="display:none;">
                {img_tag}
                <h1> Dummy Purpose</h1>
                <blockquote>{dummy_purpose}</blockquote>
                <hr>
                <h2> Domain</h2>
                <ul>
                    {domain_html}
                </ul>
                <hr>
                <h2> Purpose</h2>
                <blockquote>{purpose}</blockquote>
                <hr>
                <h2 class='instructions-title'> Instructions</h2>
                <div class='instructions'>
                    {instructions_html}
                </div>
                <hr>
                <h2 class='example-title'>💡 Example</h2>
                <div class='example-block'>{example}</div>
            </div>
            """
            pages.append(page_html)

        self._write_html_file(folder_name, pages)

    def _get_dynamic_models(self):
        prompt = [self.to_gemini_text("""

                <?xml version="1.0" encoding="UTF-8"?>
                <mxfile host="app.diagrams.net" agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36 OPR/123.0.0.0 (Edition std-1)" scale="1" border="0" version="29.2.1">
                <diagram name="Page-1" id="52WSSQY44Syu0KaLoH2f">
                    <mxGraphModel dx="904" dy="540" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="850" pageHeight="1100" math="0" shadow="0">
                    <root>
                        <mxCell id="0" />
                        <mxCell id="1" parent="0" />
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-9" edge="1" parent="1" source="SZ6LrarAsvAYW6XfAdCS-1" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0;exitY=0.5;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-8" value="Intervene only when asked">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-10" edge="1" parent="1" source="SZ6LrarAsvAYW6XfAdCS-1" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-11" value="Intervene in defined progressions">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="730" y="165" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="SZ6LrarAsvAYW6XfAdCS-1" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Choose mode" vertex="1">
                        <mxGeometry height="60" width="120" x="310" y="55" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-14" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-8" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-13">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-8" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Mode 1&lt;div&gt;(limit surveillance)&amp;nbsp;&lt;/div&gt;" vertex="1">
                        <mxGeometry height="60" width="120" x="90" y="165" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-78" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-11" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-62">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-11" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Mode 2&lt;div&gt;(full time&amp;nbsp;surveillance)&lt;/div&gt;" vertex="1">
                        <mxGeometry height="60" width="120" x="520" y="165" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-16" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-13" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-15">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-13" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="User asks for a dish with or without specification (vegan, gluten free, high in protein etc.)&lt;div&gt;&lt;br&gt;&lt;/div&gt;" vertex="1">
                        <mxGeometry height="90" width="120" x="90" y="275" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-18" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-15" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-17" value="dish selected">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-19" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-15" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-13" value="if unsatisfied">
                        <mxGeometry relative="1" x="0.001" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-15" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Bono fetches available recipes and asks which one to follow" vertex="1">
                        <mxGeometry height="60" width="120" x="90" y="395" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-22" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-17" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.25;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-21">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="70" y="655" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-28" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-22" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="all at a time" vertex="1">
                        <mxGeometry relative="1" x="-0.2379" y="-1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-25" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-17" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.75;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-24" value="one at a time&lt;div&gt;&lt;br&gt;&lt;/div&gt;">
                        <mxGeometry relative="1" x="-0.1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-17" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Bono asks the user if it should read the whole recipe or read them step by step as user finishes each step" vertex="1">
                        <mxGeometry height="90" width="120" x="90" y="515" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-26" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-21" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;entryX=0.25;entryY=0;entryDx=0;entryDy=0;exitX=0.5;exitY=1;exitDx=0;exitDy=0;" target="uT3iWKGGlm-eux6KrFaj-29">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="70" y="715" as="sourcePoint" />
                            <mxPoint x="140" y="815" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-30" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-26" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="ask" vertex="1">
                        <mxGeometry relative="1" x="-0.1079" y="1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-43" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-21" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.25;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-32" value="no action">
                        <mxGeometry relative="1" x="-0.5714" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-21" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Chef Bono reads all the recipe" vertex="1">
                        <mxGeometry height="60" width="120" x="10" y="655" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-27" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-24" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.75;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-29">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="170" y="815" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-31" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-27" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="ask&lt;div&gt;&lt;br&gt;&lt;/div&gt;" vertex="1">
                        <mxGeometry relative="1" x="-0.0142" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-42" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-24" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.75;exitY=1;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-32" value="no action">
                        <mxGeometry relative="1" x="-0.5716" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-24" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Chef Bono reads one step at a time when the user tells Bono to do so" vertex="1">
                        <mxGeometry height="60" width="120" x="170" y="655" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-41" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-29" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0.75;exitDx=0;exitDy=0;" value="ask">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="210.33333333333337" y="840" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-44" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-29" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-32" value="no action">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-29" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="User ask any question about preperation, food, how to cut the food, is the food cooked, what material the shouldn&#39;t use, does the size corret, or ask for a recipe adjsustment etc." vertex="1">
                        <mxGeometry height="155" width="120" x="90" y="815" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-105" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-32" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-100">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-32" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Dish is ready" vertex="1">
                        <mxGeometry height="60" width="120" x="90" y="1250" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-36" parent="1" style="ellipse;whiteSpace=wrap;html=1;" value="Restart&lt;div&gt;&amp;nbsp;(can be selected at anytime)&lt;/div&gt;" vertex="1">
                        <mxGeometry height="80" width="120" x="310" y="455" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-61" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-62" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-65">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-62" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="User asks for a dish with or without specification (vegan, gluten free, high in protein etc.)&lt;div&gt;&lt;br&gt;&lt;/div&gt;" vertex="1">
                        <mxGeometry height="90" width="120" x="520" y="275" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-63" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-65" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-69" value="dish selected">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-64" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-65" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-62" value="if unsatisfied">
                        <mxGeometry relative="1" x="0.001" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-65" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Bono fetches available recipes and asks which one to follow" vertex="1">
                        <mxGeometry height="60" width="120" x="520" y="395" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-66" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-69" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.25;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="500" y="655" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-67" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-66" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="all at a time" vertex="1">
                        <mxGeometry relative="1" x="-0.2379" y="-1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-68" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-69" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.75;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-75" value="one at a time&lt;div&gt;&lt;br&gt;&lt;/div&gt;">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-85" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-69" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-84" value="trigggered">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-69" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Bono asks the user if it should read the whole recipe or read them step by step as user finishes each step" vertex="1">
                        <mxGeometry height="90" width="120" x="520" y="515" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-70" edge="1" parent="1" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;entryX=0.25;entryY=0;entryDx=0;entryDy=0;exitX=0.5;exitY=1;exitDx=0;exitDy=0;" target="uT3iWKGGlm-eux6KrFaj-77">
                        <mxGeometry relative="1" as="geometry">
                            <Array as="points">
                            <mxPoint x="490" y="715" />
                            <mxPoint x="490" y="760" />
                            <mxPoint x="550" y="760" />
                            </Array>
                            <mxPoint x="500" y="715" as="sourcePoint" />
                            <mxPoint x="570" y="815" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-71" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-70" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="ask" vertex="1">
                        <mxGeometry relative="1" x="-0.1079" y="1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-86" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-72" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.25;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-83" value="Interrupt">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-95" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-72" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-93">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-96" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-95" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="no action&amp;nbsp;" vertex="1">
                        <mxGeometry relative="1" x="-0.3307" y="1" as="geometry">
                            <mxPoint x="-1" y="230" as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-72" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Chef Bono reads all the recipe" vertex="1">
                        <mxGeometry height="60" width="120" x="440" y="655" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-73" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-75" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.75;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-77">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="600" y="815" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-74" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-73" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="ask&lt;div&gt;&lt;br&gt;&lt;/div&gt;" vertex="1">
                        <mxGeometry relative="1" x="-0.0142" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-80" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-75" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.75;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-82">
                        <mxGeometry relative="1" as="geometry">
                            <Array as="points">
                            <mxPoint x="690" y="685" />
                            <mxPoint x="779" y="685" />
                            </Array>
                            <mxPoint x="780" y="842.5" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-81" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-80" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="Triggered" vertex="1">
                        <mxGeometry relative="1" x="-0.0314" y="-1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-87" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-75" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.75;exitY=1;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-83" value="Interrupt">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-98" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-75" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=1;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-93" value="no action">
                        <mxGeometry relative="1" x="0.3797" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-75" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Chef Bono reads one step at a time" vertex="1">
                        <mxGeometry height="60" width="120" x="600" y="655" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-76" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-77" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0.75;exitDx=0;exitDy=0;" value="ask">
                        <mxGeometry relative="1" as="geometry">
                            <mxPoint x="640.3333333333334" y="840" as="targetPoint" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-89" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-77" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.25;exitY=1;exitDx=0;exitDy=0;entryX=0.25;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-83">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-91" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-89" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="Interrupt" vertex="1">
                        <mxGeometry relative="1" x="-0.6095" y="-3" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-77" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="User ask any question about preperation, food, how to cut the food, is the food cooked, what material the shouldn&#39;t use, does the size corret, or ask for a recipe adjsustment etc." vertex="1">
                        <mxGeometry height="160" width="120" x="520" y="790" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-82" parent="1" style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;" value="Chef Bono automatically intervenes, when the user finishes a step, to read the next" vertex="1">
                        <mxGeometry height="118.75" width="118.75" x="720" y="820" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-90" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-83" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.75;exitY=0;exitDx=0;exitDy=0;entryX=0.75;entryY=1;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-77">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-92" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-90" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="ask" vertex="1">
                        <mxGeometry relative="1" x="0.1651" y="-4" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-94" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-83" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-93">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-99" connectable="0" parent="uT3iWKGGlm-eux6KrFaj-94" style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];" value="no action" vertex="1">
                        <mxGeometry relative="1" x="-0.2042" y="1" as="geometry">
                            <mxPoint as="offset" />
                        </mxGeometry>
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-83" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Bono Intervenes when following scenarios happen: detected something off, detected something dangerous, timer is done for the food, the user forgets to clean the cooking area after the meal is ready. Or when the step is completed, if triggered." vertex="1">
                        <mxGeometry height="210" width="120" x="520" y="990" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-84" parent="1" style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;" value="Chef Bono sets alarms for the food, if the recipe includes cooking duration, when the user starts cooking." vertex="1">
                        <mxGeometry height="130" width="130" x="720" y="520" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-104" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-93" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;" target="uT3iWKGGlm-eux6KrFaj-100">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-93" parent="1" style="rounded=0;whiteSpace=wrap;html=1;" value="Dish is ready" vertex="1">
                        <mxGeometry height="60" width="120" x="520" y="1250" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-100" parent="1" style="ellipse;whiteSpace=wrap;html=1;" value="Finish" vertex="1">
                        <mxGeometry height="80" width="120" x="300" y="1350" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-101" parent="1" style="ellipse;whiteSpace=wrap;html=1;" value="Stop&lt;div&gt;&amp;nbsp;(can be selected at anytime)&lt;/div&gt;" vertex="1">
                        <mxGeometry height="80" width="120" x="310" y="290" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-102" parent="1" style="ellipse;whiteSpace=wrap;html=1;" value="&lt;div&gt;Continue&lt;/div&gt;&lt;div&gt;&amp;nbsp;(can be selected at anytime)&lt;/div&gt;" vertex="1">
                        <mxGeometry height="80" width="120" x="310" y="375" as="geometry" />
                        </mxCell>
                        <mxCell id="uT3iWKGGlm-eux6KrFaj-103" edge="1" parent="1" source="uT3iWKGGlm-eux6KrFaj-29" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=1;exitDx=0;exitDy=0;" target="uT3iWKGGlm-eux6KrFaj-29">
                        <mxGeometry relative="1" as="geometry" />
                        </mxCell>
                    </root>
                    </mxGraphModel>
                </diagram>
                </mxfile>
            
        """)]

        response = self._ask_and_check(
            prompt=prompt,
            chat=self._get_new_chat(),
            build_type="get_state_machine_diagram_code",
            temperature=0,
            top_p=0.1,
            top_k=10,
        )

        text = response["mermaid_syntax"]

        with open("state_machine.txt", "w") as f:
            f.write(text)

    def _get_max_acceptable_index(
        self, algorithms, instruction="Do this do that", chat=None
    ):
        token_count = 0
        index = 0
        for alg in algorithms:
            token_count += self._get_token_count(
                [
                    self.to_gemini_text(alg[0]),
                    self.to_gemini_text(alg[1]),
                    self.to_gemini_text(alg[2]),
                    self.to_gemini_text(alg[3]),
                    self.to_gemini_text(alg[4]),
                ]
            )
            print(f"Token count after adding algorithm {index}: {token_count}")
            if token_count > chat.output_token_limit * 0.8:
                break
            index += 1
            print(f"Acceptable index updated to: {index}")
        return index

    def _get_outputs(self, outputs_type, response):
        outputs = ""
        if outputs_type == "find_relation":
            if response is not NULL:
                outputs += (
                    f"Relation_array_length : {len(response["relation_score_array"])}\n"
                )

        return None

    def _turn_parts_to_markdown(self, text):
        new_text1 = markdown.markdown(
            text,
            extensions=[
                "fenced_code",
                "tables",
                "codehilite",
                "nl2br",
                "toc",
                "sane_lists",
                "smarty",
                "admonition",
                "attr_list",
                "def_list",
                "abbr",
                "footnotes",
                "meta",
                "md_in_html",
            ],
        )

        return new_text1
        # new_text = text
        # patterns = [
        #     r"```[\s\S]*?```",  # Code blocks
        #     r"`[^`]+`",  # Inline code
        #     r"\$\$[\s\S]*?\$\$",  # LaTeX formulas
        #     r"^#+ .*$",  # Headings
        #     r"^\s*[-*+]\s.*$",  # Lists
        #     r"\[[^\]]+\]\([^)]+\)",  # Links
        #     r"!\[[^\]]*\]\([^)]+\)",  # Images
        #     r"^>.*$",  # Blockquotes
        #     r"(?:\|.*\n)+",  # Tables
        # ]
        # for pattern in patterns:
        #     for m in re.finditer(pattern, new_text, re.MULTILINE):
        #         new_text = new_text.replace(
        #             m.group(0),
        #             markdown.markdown(
        #                 m.group(0),
        #                 extensions=[
        #                     "fenced_code",
        #                     "tables",
        #                     "codehilite",
        #                     "nl2br",
        #                     "toc",
        #                     "sane_lists",
        #                     "smarty",
        #                     "admonition",
        #                     "attr_list",
        #                     "def_list",
        #                     "abbr",
        #                     "footnotes",
        #                     "meta",
        #                     "md_in_html",
        #                 ],
        #             ),
        #         )
        # return new_text

    def _image_to_algorithm(self, image_list, algorithm, api_key_name, lru_stack):
        try:
            client, model = self._init_gemini(api_key_name=api_key_name)
        except Exception as e:
            print(
                "[DEBUG] Failed to initialize Gemini client for API key: "
                + api_key_name
            )
            new_api_key_name = self._rotate_api_key(api_key_name, lru_stack)
            print("[DEBUG] Switching to new API key: " + new_api_key_name)
            self._image_to_algorithm(image_list, algorithm, new_api_key_name, lru_stack)
            return

        prompt = [self.to_gemini_image(image) for image in image_list]
        response = None
        temperature = 0.1
        top_p = 0.1
        top_k = 3
        try_count = 0
        while True:

            if try_count > 2:
                print(
                    "[DEBUG] Max retries reached for convert_to_algorithm for "
                    + api_key_name
                )
                new_api_key_name = self._rotate_api_key(api_key_name, lru_stack)
                print("[DEBUG] Switching to new API key: " + new_api_key_name)
                api_key_name = new_api_key_name
                self._image_to_algorithm(image, algorithm, api_key_name, lru_stack)
                return

            response = self._ask(
                client=client,
                prompt=prompt,
                chat=self._get_new_chat(),
                build_type="convert_to_algorithm",
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

            try_count += 1

            temperature = temperature * 0.8
            top_p = top_p * 0.8
            top_k = int(top_k * 0.8)

            if (
                response is not None
                and isinstance(response, dict)
                and "dummy_purpose" in response
                and "purpose" in response
                and "domain" in response
                and "instructions" in response
                and "example" in response
            ):
                break

            print("[DEBUG] Retrying convert_to_algorithm for " + api_key_name)

        algorithm.append(
            (
                image_list,
                response["dummy_purpose"],
                response["purpose"],
                response["domain"],
                response["instructions"],
                response["example"],
            )
        )
        with self.api_key_lock:
            lru_stack.append(api_key_name)

    def _image_to_algorithm_1(self, image, solutions, api_key_name, lru_stack):
        try:
            client, model = self._init_gemini(api_key_name=api_key_name)
        except Exception as e:
            print(
                "[DEBUG] Failed to initialize Gemini client for API key: "
                + api_key_name
            )
            new_api_key_name = self._rotate_api_key(api_key_name, lru_stack)
            print("[DEBUG] Switching to new API key: " + new_api_key_name)
            self._image_to_algorithm_1(image, solutions, new_api_key_name, lru_stack)
            return

        prompt = [self.to_gemini_image(image)]
        response = None
        temperature = 0.1
        top_p = 0.1
        top_k = 3
        try_count = 0
        while True:

            if try_count > 2:
                print(
                    "[DEBUG] Max retries reached for convert_to_algorithm for "
                    + api_key_name
                )
                new_api_key_name = self._rotate_api_key(api_key_name, lru_stack)
                print("[DEBUG] Switching to new API key: " + new_api_key_name)
                api_key_name = new_api_key_name
                self._image_to_algorithm_1(image, solutions, api_key_name, lru_stack)
                return

            response = self._ask(
                client=client,
                prompt=prompt,
                chat=self._get_new_chat(),
                build_type="solve_problem",
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

            try_count += 1

            temperature = temperature * 0.8
            top_p = top_p * 0.8
            top_k = int(top_k * 0.8)

            if (
                response is not None
                and isinstance(response, dict)
                and "question" in response
                and "solution" in response
            ):
                break

            print("[DEBUG] Retrying solve_problem for " + api_key_name)

        solutions.append(
            (
                [image],
                response["question"],
                (
                    response["names_of_algorithms"]
                    if response["names_of_algorithms"] is not None
                    else ["N/A"]
                ),
                response["solution"],
            )
        )
        with self.api_key_lock:
            lru_stack.append(api_key_name)

    def _image_to_algorithm_2(self, image, solutions, api_key_name, lru_stack):
        try:
            client, model = self._init_gemini(api_key_name=api_key_name)
        except Exception as e:
            print(
                "[DEBUG] Failed to initialize Gemini client for API key: "
                + api_key_name
            )
            new_api_key_name = self._rotate_api_key(api_key_name, lru_stack)
            print("[DEBUG] Switching to new API key: " + new_api_key_name)
            self._image_to_algorithm_2(image, solutions, new_api_key_name, lru_stack)
            return

        prompt = [self.to_gemini_image(image)]
        response = None
        temperature = 0.1
        top_p = 0.1
        top_k = 3
        try_count = 0
        while True:

            if try_count > 2:
                print(
                    "[DEBUG] Max retries reached for convert_to_algorithm for "
                    + api_key_name
                )
                new_api_key_name = self._rotate_api_key(api_key_name, lru_stack)
                print("[DEBUG] Switching to new API key: " + new_api_key_name)
                api_key_name = new_api_key_name
                self._image_to_algorithm_2(image, solutions, api_key_name, lru_stack)
                return

            response = self._ask(
                client=client,
                prompt=prompt,
                chat=self._get_new_chat(),
                build_type="solve_problem",
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

            try_count += 1

            temperature = temperature * 0.8
            top_p = top_p * 0.8
            top_k = int(top_k * 0.8)

            if (
                response is not None
                and isinstance(response, dict)
                and "question" in response
                and "solution" in response
                and "definition" in response
            ):
                break

            print("[DEBUG] Retrying solve_italian for " + api_key_name)

        solutions.append(
            (
                [image],
                response["question"],
                response["solution"],
                response["definition"],
            )
        )
        with self.api_key_lock:
            lru_stack.append(api_key_name)

    def _rotate_api_key(self, current_api_key_name, lru_stack):
        time.sleep(self.sleep_time_between_request_change)
        with self.api_key_lock:
            lru_stack.append(current_api_key_name)
            count = 0
            while True:

                if not lru_stack:
                    print("[DEBUG] Waiting for available API key...")
                    time.sleep(1)
                    count += 1
                    if count > 5:
                        return current_api_key_name
                    continue

                api_key_name = lru_stack[0]

                lru_stack.remove(api_key_name)
                return api_key_name

    def _fill_lru_stack(self, lru_stack, grouped_images_length, limit=None):

        key = 0
        index = 0
        while key is not None:
            try:
                key = os.getenv(f"GEMINI_KEY{index+1}")
            except Exception:
                key = None

            if key is not None:
                if index >= min(
                    grouped_images_length, limit if limit is not None else float("inf")
                ):
                    lru_stack.append(f"GEMINI_KEY{index+1}")

            index += 1

        if limit is not None:
            index = min(limit + 1, index)

        self.sleep_time_between_request_change = 60 / ((len(lru_stack) / index) + 1)

        return index - 1
