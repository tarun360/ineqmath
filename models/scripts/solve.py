import os
import sys
import json
import argparse
import random
import time
import atexit
import subprocess
from typing import List, Dict, Any
from datasets import load_dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv
load_dotenv()

import concurrent.futures
from tqdm import tqdm


class ProblemSolver:
    
    BOUND_HINT_PROMPT = "Task description: Please solve the problem with clear, rigorous, and logically sound steps. At the end of your response, state your answer in exactly this format: 'The answer is $C=X$', where X is your calculated numerical bound value. Example: 'The answer is $C=1$'."
    RELATION_HINT_PROMPT = "Task description: Please solve the problem with clear, rigorous, and logically sound steps. At the end of your response, state your answer in exactly this format: 'The answer is (Letter) Symbol', where Letter is one of the given options. Example: 'The answer is (A) $\\leq$'."
    
    def __init__(self, llm_engine_name: str, use_cache: bool = False, vllm_config_path: str = None, 
                 vllm_port: int = 8888, enable_lora: bool = False, lora_modules: str = None, max_lora_rank: int = 64):
        from models.engines.factory import create_llm_engine
        self.vllm_config_path = vllm_config_path
        self.vllm_port = vllm_port
        self.enable_lora = enable_lora
        self.lora_modules = lora_modules
        self.max_lora_rank = max_lora_rank
        self.engine_name = llm_engine_name
        self.vllm_server_process = None
        # if vllm, set up the vllm server
        if llm_engine_name.startswith("vllm-"):
            self.setup_vllm_server()
            # Register cleanup function to be called when script exits
            atexit.register(self.cleanup)
        self.llm_engine = create_llm_engine(llm_engine_name, use_cache, vllm_port=self.vllm_port)
        
    def cleanup(self):
        """Clean up resources, especially VLLM server process"""
        if hasattr(self, 'vllm_server_process') and self.vllm_server_process is not None:
            print("Terminating VLLM server...")
            try:
                self.vllm_server_process.terminate()
                # Wait a bit for graceful termination
                try:
                    self.vllm_server_process.wait(timeout=10)
                    print("VLLM server terminated gracefully.")
                except subprocess.TimeoutExpired:
                    print("VLLM server didn't terminate gracefully, forcing kill...")
                    self.vllm_server_process.kill()
                    self.vllm_server_process.wait()
                    print("VLLM server killed.")
            except Exception as e:
                print(f"Error during VLLM server cleanup: {e}")
            finally:
                self.vllm_server_process = None

    def __del__(self):
        """Destructor to ensure cleanup happens"""
        self.cleanup()
        
    def build_query_o1(self, problem: str, prob_type: str) -> str:
        if prob_type == "bound":
            task_hint = f"{self.BOUND_HINT_PROMPT}"
        elif prob_type == "relation":
            task_hint = f"{self.RELATION_HINT_PROMPT}"
        else:
            raise ValueError(f"Unknown problem type: {prob_type}")
    
        query = f"Problem: {problem}\n\nHint: {task_hint}"
        return query

    def setup_vllm_server(self) -> None:
        # Check if vllm is installed
        try:
            import vllm
        except ImportError:
            raise ImportError("If you'd like to use VLLM models, please install the vllm package by running `pip install vllm`.")
        
        # Validate config path if provided
        if self.vllm_config_path is not None and not os.path.exists(self.vllm_config_path):
            raise ValueError(f"VLLM config path does not exist: {self.vllm_config_path}")
            
        # Start the VLLM server
        command = ["vllm", "serve", self.engine_name.replace("vllm-", ""), "--port", str(self.vllm_port), "--host", "0.0.0.0"]
        
        # Add LoRA support if enabled
        if self.enable_lora:
            command.extend(["--enable-lora"])
            command.extend(["--max-lora-rank", str(self.max_lora_rank)])
            
            # Parse and add LoRA modules
            if self.lora_modules:
                for module_spec in self.lora_modules.split(','):
                    module_spec = module_spec.strip()
                    if '=' in module_spec:
                        command.extend(["--lora-modules", module_spec])
                    else:
                        print(f"Warning: Invalid LoRA module specification: {module_spec}")
        
        if self.vllm_config_path is not None:
            command = ["vllm", "serve", "--config", self.vllm_config_path, "--port", str(self.vllm_port), "--host", "0.0.0.0"]

        import threading
        import queue
        
        # Use queues to handle output from both stdout and stderr without deadlocks
        def enqueue_output(pipe, queue_obj):
            for line in iter(pipe.readline, ''):
                if line:
                    queue_obj.put(line)
            pipe.close()
        
        vllm_process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            bufsize=1  # Line buffered
        )
        
        # Create queues and threads for non-blocking reading
        stdout_queue = queue.Queue()
        stderr_queue = queue.Queue()
        
        stdout_thread = threading.Thread(target=enqueue_output, args=(vllm_process.stdout, stdout_queue))
        stderr_thread = threading.Thread(target=enqueue_output, args=(vllm_process.stderr, stderr_queue))
        
        stdout_thread.daemon = True
        stderr_thread.daemon = True
        stdout_thread.start()
        stderr_thread.start()
        
        print("Starting VLLM server...")
        startup_complete = False
        
        while not startup_complete:
            # Check if process has terminated
            if vllm_process.poll() is not None:
                print("VLLM server process terminated unexpectedly. Please check the output above for more information.")
                break
            
            # Read from stdout queue
            try:
                while True:
                    output = stdout_queue.get_nowait().strip()
                    if output:
                        print("VLLM server:", output)
                        if "Application startup complete." in output:
                            startup_complete = True
                            break
            except queue.Empty:
                pass
            
            # Read from stderr queue
            try:
                while True:
                    error = stderr_queue.get_nowait().strip()
                    if error:
                        print("VLLM server:", error)
                        if "Application startup complete." in error:
                            startup_complete = True
                            break
            except queue.Empty:
                pass
            
            if startup_complete:
                print("VLLM server started successfully.")
                break
                
            time.sleep(0.1)  # Short sleep to prevent busy waiting

        self.vllm_server_process = vllm_process
    
    def build_query(self, problem: str, prob_type: str, task_prompt: str = "", shot_num: int = 0) -> str:
        if prob_type == "bound":
            task_hint = f"{self.BOUND_HINT_PROMPT}\n\n"
        elif prob_type == "relation":
            task_hint = f"{self.RELATION_HINT_PROMPT}\n\n"
        else:
            raise ValueError(f"Unknown problem type: {prob_type}")

        task_prompt = f"{task_prompt}\n\n" if task_prompt else ""
        
        if shot_num == 0:
            demonstrations = ""
        else:
            # TODO: Implement this
            demonstrations = ""  

        query = f"{task_hint}{task_prompt}{demonstrations}Problem: {problem}\n\nSolution:"
        return query

    def build_md_text(self, problem: str, query: str, response: str) -> str:
        text = f"""
## Problem

{problem}

## Query

{query}

## Response

{response}
"""
        return text.strip()

    def process_problem_with_retry(self, data: Dict[str, Any], output_dir: str, task_prompt: str, shot_num: int, max_retries: int = 3, **kwargs) -> None:
        """Process a problem with retry mechanism"""
        data_id = data["annot_id"] if "annot_id" in data else data["data_id"]
        
        for attempt in range(max_retries):
            try:
                problem = data["problem"]
                prob_type = data["type"]
                if "o1" in self.engine_name:
                    query = self.build_query_o1(problem, prob_type)
                else:
                    query = self.build_query(problem, prob_type, task_prompt, shot_num)
                
                response = self.llm_engine(query, **kwargs)
                
                if not response:
                    print(f'Response is empty for {data_id}, attempt {attempt + 1}/{max_retries}')
                    if attempt == max_retries - 1:
                        result = {**data, "prompt": query, "response": "", "success": False, "error": "Empty response after all retries"}
                        self._save_results(result, output_dir, problem, query)
                        return
                    time.sleep(1)  # Brief pause before retry
                    continue
                
                if type(response) == str:
                    result = {**data, "prompt": query, "response": response, "success": True, "error": None}
                    self._save_results(result, output_dir, problem, query)
                    return  # Success, exit retry loop
                else:
                    print(f"Response of problem {data_id} is not a string. Response: {response}, attempt {attempt + 1}/{max_retries}")
                    if attempt == max_retries - 1:
                        result = {**data, "prompt": query, "response": "", "success": False, "error": f"Response is not a string after all retries. Response: {response}"}
                        self._save_results(result, output_dir, problem, query)
                        return
                    time.sleep(1)  # Brief pause before retry
                    continue
                    
            except Exception as e:
                print(f"Error processing problem {data_id}, attempt {attempt + 1}/{max_retries}: {str(e)}")
                if attempt == max_retries - 1:
                    result = {**data, "query": query if 'query' in locals() else "", "response": "", "success": False, "error": f"Failed after {max_retries} attempts. Last error: {str(e)}"}
                    self._save_results(result, output_dir, problem if 'problem' in locals() else "", query if 'query' in locals() else "")
                    return
                time.sleep(2)  # Longer pause before retry for exceptions

    def process_problem(self, data: Dict[str, Any], output_dir: str, task_prompt: str, shot_num: int, **kwargs) -> None:
        """Legacy method - now calls process_problem_with_retry with default retries"""
        self.process_problem_with_retry(data, output_dir, task_prompt, shot_num, max_retries=3, **kwargs)

    def _save_results(self, result: Dict, output_dir: str, problem: str, query: str) -> None:
        os.makedirs(output_dir, exist_ok=True)

        data_id = result["annot_id"] if "annot_id" in result else result["data_id"] # NOTE
        
        # Save JSON result
        json_path = os.path.join(output_dir, f"{data_id}.json")
        with open(json_path, "w") as f:
            json.dump(result, f, indent=4)

        # Save markdown
        md_text = self.build_md_text(problem, query, result["response"])
        md_path = os.path.join(output_dir, f"{data_id}.md")
        with open(md_path, "w") as f:
            f.write(md_text)

    def load_existing_results(self, output_dir: str) -> Dict[str, Dict[str, Any]]:
        """Load existing results from the output directory"""
        existing_results = {}
        print(f"Looking for existing results in: {output_dir}")
        
        if not os.path.exists(output_dir):
            print(f"Output directory does not exist: {output_dir}")
            
            # Check if this might be a Docker environment and look for host system backup
            if "/workspace/scratch" in output_dir:
                host_backup_dir = output_dir.replace("/workspace/scratch", "../../")
                print(f"Checking host system backup location: {host_backup_dir}")
                if os.path.exists(host_backup_dir):
                    print(f"Found host system backup, copying to current location...")
                    import shutil
                    try:
                        shutil.copytree(host_backup_dir, output_dir, dirs_exist_ok=True)
                        print(f"Successfully copied existing results from host system")
                    except Exception as e:
                        print(f"Failed to copy from host system: {e}")
                        return existing_results
                else:
                    print(f"Host system backup not found either")
                    return existing_results
            else:
                return existing_results
        
        print(f"Output directory exists: {output_dir}")
        files = os.listdir(output_dir)
        json_files = [f for f in files if f.endswith('.json')]
        print(f"Found {len(files)} total files, {len(json_files)} JSON files")
        
        for filename in json_files:
            file_path = os.path.join(output_dir, filename)
            try:
                with open(file_path, 'r') as f:
                    result = json.load(f)
                    data_id = result.get("annot_id") or result.get("data_id")
                    if data_id:
                        existing_results[data_id] = result
                        print(f"Loaded result for {data_id}")
                    else:
                        print(f"Warning: No data_id or annot_id found in {filename}")
            except Exception as e:
                print(f"Error loading existing result {filename}: {str(e)}")
        
        print(f"Successfully loaded {len(existing_results)} existing results")
        return existing_results

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_data_path", type=str, default="../../data/final_data_250320/data/test_data_241127.json")
    parser.add_argument("--llm_engine_name", type=str, default="gpt-4o-mini")
    parser.add_argument("--max_tokens", type=int, default=3000)
    parser.add_argument("--use_cache", action="store_true", default=False)
    parser.add_argument("--task_prompt", type=str,  default="")
    parser.add_argument("--prompt_dir", type=str, default="prompts")
    parser.add_argument("--shot_num", type=int, default=0)
    parser.add_argument("--test_num", type=int, default=1, help="-1 means all.")
    parser.add_argument("--run_label", type=str, default="exp1")
    parser.add_argument("--output_path", type=str, default="../../results/baselines_test_data_250320")
    parser.add_argument("--max_workers", type=int, default=1)
    parser.add_argument("--dev", action="store_true", default=False, help="Use full dataset. If not set, start from index 100.")
    parser.add_argument("--vllm_config_path", type=str, default=None, help="Path to VLLM config file.")
    
    # LoRA and vLLM server configuration
    parser.add_argument("--vllm_port", type=int, default=8888, help="Port for vLLM server.")
    parser.add_argument("--enable_lora", action="store_true", default=False, help="Enable LoRA support in vLLM.")
    parser.add_argument("--lora_modules", type=str, default=None, help="LoRA modules in format 'name=path,name2=path2'")
    parser.add_argument("--max_lora_rank", type=int, default=64, help="Maximum LoRA rank.")
    
    # Retry configuration
    parser.add_argument("--max_retries", type=int, default=3, help="Maximum number of retries for failed problems")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from failed results (default: True)")
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()
    
    # Load test data
    if os.path.exists(args.test_data_path):
        with open(args.test_data_path, "r") as f:
            test_data: List[Dict[str, Any]] = json.load(f)
    else:
        print(f"File {args.test_data_path} not found, loading from HuggingFace dataset")
        # Login using e.g. `huggingface-cli login` to access this dataset
        ds = load_dataset("AI4Math/IneqMath")
        test_data = [dict(item) for item in ds['test']]  # Convert Dataset to list of dicts

    # Initialize solver
    solver = ProblemSolver(args.llm_engine_name, args.use_cache, args.vllm_config_path, 
                 vllm_port=args.vllm_port, enable_lora=args.enable_lora, lora_modules=args.lora_modules, max_lora_rank=args.max_lora_rank)
    
    try:    
        if args.test_num > 0:
            random.seed(42)  # Set seed for reproducibility
            test_data = random.sample(test_data, min(args.test_num, len(test_data)))
        print(f"We have {len(test_data)} test cases in total.")
        
        output_dir = os.path.join(args.output_path, args.run_label, "raw")
        print(f"Output directory: {output_dir}")
        
        # Load existing results if resuming
        existing_results = {}
        if args.resume:
            print("Loading existing results...")
            existing_results = solver.load_existing_results(output_dir)
            print(f"Found {len(existing_results)} existing results")
            
            if len(existing_results) == 0:
                print("No existing results found - this appears to be a first-time run")
            else:
                print(f"Resuming from previous run with {len(existing_results)} existing results")
        else:
            print("Resume disabled, starting fresh")
        
        # Determine which problems to process
        test_data_to_process = []
        failed_data_to_retry = []
        
        for data in test_data:
            data_id = data["annot_id"] if "annot_id" in data else data["data_id"]
            
            if data_id in existing_results:
                existing_result = existing_results[data_id]
                if existing_result.get("success", False):
                    print(f"Skipping {data_id}: already processed successfully")
                else:
                    print(f"Will retry {data_id}: previous attempt failed")
                    failed_data_to_retry.append(data)
            else:
                test_data_to_process.append(data)
        
        # Process failed results first (retry them)
        if failed_data_to_retry:
            print(f"Retrying {len(failed_data_to_retry)} failed problems...")
            kwargs = {"max_tokens": args.max_tokens}
            
            if args.max_workers > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                    futures = [executor.submit(solver.process_problem_with_retry, data, output_dir, args.task_prompt, args.shot_num, args.max_retries, **kwargs) for data in failed_data_to_retry]
                    for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Retrying failed problems"):
                        future.result()
            else:
                for data in failed_data_to_retry:
                    solver.process_problem_with_retry(data, output_dir, args.task_prompt, args.shot_num, args.max_retries, **kwargs)
        
        # Process new problems
        if test_data_to_process:
            print(f"Processing {len(test_data_to_process)} new test cases...")
            kwargs = {"max_tokens": args.max_tokens}
            
            if args.max_workers > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                    futures = [executor.submit(solver.process_problem_with_retry, data, output_dir, args.task_prompt, args.shot_num, args.max_retries, **kwargs) for data in test_data_to_process]
                    for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing new problems"):
                        future.result()
            else:
                for data in test_data_to_process:
                    solver.process_problem_with_retry(data, output_dir, args.task_prompt, args.shot_num, args.max_retries, **kwargs)

        # Final summary
        print("\n" + "="*50)
        print("PROCESSING SUMMARY")
        print("="*50)
        print(f"Total test cases: {len(test_data)}")
        print(f"Existing results loaded: {len(existing_results)}")
        print(f"Failed problems retried: {len(failed_data_to_retry)}")
        print(f"New problems processed: {len(test_data_to_process)}")
        print(f"Output directory: {output_dir}")
        print("="*50)

        print("Done!")
    
    finally:
        # Ensure cleanup happens
        solver.cleanup()
