import json
import logging
import os
import requests
import time
from typing import Optional, Dict

logger = logging.getLogger(__name__)

SKELETON_PROMPT = """你是专业的文章结构化解析专家，请对输入的完整文章进行拆解，严格提取核心信息，输出标准JSON结构。要求：1. 精准提炼全文核心论点、关键数据、专业术语；2. 区分段落结构类型（开篇/正文/案例/分析/总结）；3. 不遗漏、不篡改任何事实与数据；4. 严格匹配指定JSON Schema输出，禁止多余话术。

文章内容：
{article_content}

请严格按照以下JSON Schema输出：
{{
  "title": "原文完整标题",
  "key_points": [{{"id": "kp_01", "content": "单条核心论点内容"}}],
  "data_points": [{{"id": "dp_01", "content": "原文关键数据、公式、实验结果、统计数值"}}],
  "terms": [{{"id": "t_01", "content": "原文专业术语、专有名词、固定概念"}}],
  "structure": [{{"section": "段落序号", "type": "introduction/body/conclusion/case/analysis"}}]
}}

只输出JSON，不要任何其他文字。"""


class ArticleAnalyzer:
    def __init__(self, config):
        self.config = config
        self.api_key = os.environ.get("GLM_API_KEY")
        self.api_base = config.get("glm_api", {}).get("api_base", "https://open.bigmodel.cn/api/paas/v4")
        self.model_name = config.get("glm_api", {}).get("model_name", "glm-4.5-air")
        self.timeout = config.get("glm_api", {}).get("timeout", 180)
        self.retry_times = config.get("glm_api", {}).get("retry_times", 3)
        logger.info(f"ArticleAnalyzer initialized - model: {self.model_name}, base: {self.api_base}, timeout: {self.timeout}")

    def _ensure_api_key(self):
        self.api_key = os.environ.get("GLM_API_KEY")
        
        if not self.api_key:
            while True:
                print("\n请输入智普AI API密钥（可在 https://open.bigmodel.cn/ 获取）：")
                print("提示：API密钥格式类似 'xxxxxxxx.xxxxxx'，不是URL链接")
                self.api_key = input("> ").strip()
                
                if not self.api_key:
                    print("❌ 错误：API密钥不能为空")
                    logger.warning("API key input is empty")
                    continue
                
                if self.api_key.startswith("http"):
                    print("❌ 错误：您输入的是URL链接，请输入API密钥")
                    logger.warning("User entered URL instead of API key")
                    self.api_key = ""
                    continue
                
                os.environ["GLM_API_KEY"] = self.api_key
                logger.info(f"API key provided and saved to environment (masked: {self.api_key[:8]}...)")
                print("✅ API密钥已保存，后续无需重复输入")
                return True
        
        logger.info(f"API key loaded from environment (masked: {self.api_key[:8]}...)")
        return True

    def _save_prompt(self, prompt: str, round_name: str):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = "data/output"
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"prompt_{round_name}_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"=== {round_name} ===\n")
            f.write(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Prompt长度：{len(prompt)} 字符\n")
            f.write("=" * 60 + "\n\n")
            f.write(prompt)
        
        logger.info(f"Prompt for {round_name} saved to: {filepath}")
        print(f"  📝 发送给大模型的Prompt已保存：{filename}")
        
        return filepath

    def _call_glm_api(self, prompt: str) -> Optional[str]:
        if not self._ensure_api_key():
            return None

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 4096
        }

        self._save_prompt(prompt, "article_analysis")

        logger.info("=" * 60)
        logger.info("GLM API CALL - Article Analysis")
        logger.info("=" * 60)
        logger.info(f"Model: {self.model_name}")
        logger.info(f"Endpoint: {self.api_base}/chat/completions")
        logger.info(f"Temperature: {payload['temperature']}")
        logger.info(f"Max tokens: {payload['max_tokens']}")
        logger.info(f"Timeout: {self.timeout}s")
        logger.info(f"Retry times: {self.retry_times}")
        logger.info(f"Prompt length: {len(prompt)} characters")
        logger.info(f"Prompt full content: {prompt}")

        print(f"\n⏳ 正在调用智普AI API ({self.model_name})... 请稍候（预计需要10-30秒）")

        session = requests.Session()
        session.trust_env = True
        
        current_timeout = self.timeout

        for attempt in range(self.retry_times + 1):
            try:
                logger.info(f"API request attempt {attempt + 1}/{self.retry_times + 1}, timeout={current_timeout}s")
                if attempt > 0:
                    print(f"  第 {attempt + 1} 次重试... (超时时间: {current_timeout}秒)")
                else:
                    print(f"  第 {attempt + 1} 次请求... (超时时间: {current_timeout}秒)")
                
                response = session.post(
                    f"{self.api_base}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=current_timeout
                )
                
                logger.info(f"API response status code: {response.status_code}")
                logger.info(f"API response headers: {dict(response.headers)}")
                logger.info(f"API response raw body: {response.text}")
                
                if response.status_code == 200:
                    result = response.json()
                    logger.info(f"API response parsed successfully")
                    logger.info(f"Response keys: {list(result.keys())}")
                    
                    if "choices" in result and len(result["choices"]) > 0:
                        choice = result["choices"][0]
                        logger.info(f"Choice keys: {list(choice.keys())}")
                        
                        if "message" in choice and "content" in choice["message"]:
                            content = choice["message"]["content"]
                            logger.info(f"Message content length: {len(content) if content else 0}")
                            logger.info(f"Message content full: {content}")
                            
                            if content and len(content) > 0:
                                logger.info(f"GLM API call succeeded (attempt {attempt + 1})")
                                return content
                            else:
                                logger.error("GLM API returned empty content")
                        else:
                            logger.error(f"Message structure invalid: {choice}")
                    else:
                        logger.error(f"No choices in response: {result}")
                else:
                    logger.error(f"API error: status={response.status_code}, body={response.text}")
                    
                    response.raise_for_status()
                    
            except requests.exceptions.Timeout:
                logger.error(f"GLM API call timed out (attempt {attempt + 1}), timeout={current_timeout}s")
                if attempt < self.retry_times:
                    current_timeout += 30
                    logger.info(f"Retrying... ({attempt + 1}/{self.retry_times}), new timeout={current_timeout}s")
            except requests.exceptions.ProxyError:
                logger.error(f"GLM API proxy error (attempt {attempt + 1}), disabling proxy")
                session.trust_env = False
                if attempt < self.retry_times:
                    logger.info(f"Retrying without proxy... ({attempt + 1}/{self.retry_times})")
            except Exception as e:
                logger.error(f"GLM API call failed (attempt {attempt + 1}): {str(e)}")
                logger.error(f"Exception type: {type(e).__name__}")
                if attempt < self.retry_times:
                    logger.info(f"Retrying... ({attempt + 1}/{self.retry_times})")
        
        logger.error("All GLM API attempts failed")
        return None

    def _fix_truncated_json(self, json_str: str) -> str:
        logger.info("Attempting to fix truncated JSON")
        
        original_len = len(json_str)
        logger.info(f"Original JSON length: {original_len}")
        
        json_str = json_str.rstrip()
        
        last_char = json_str[-1] if json_str else ''
        logger.info(f"Last character: '{last_char}' (ascii: {ord(last_char) if last_char else 0})")
        
        open_braces = json_str.count('{')
        close_braces = json_str.count('}')
        open_brackets = json_str.count('[')
        close_brackets = json_str.count(']')
        open_quotes = json_str.count('"')
        
        logger.info(f"Bracket counts - {{: {open_braces}, }}: {close_braces}, [: {open_brackets}, ]: {close_brackets}, \": {open_quotes}")
        
        if open_quotes % 2 != 0:
            logger.info("Odd number of quotes detected, adding closing quote")
            json_str += '"'
            open_quotes += 1
        
        last_colon_pos = json_str.rfind(':')
        if last_colon_pos > 0:
            after_colon = json_str[last_colon_pos + 1:].strip()
            if after_colon.startswith('"') and not after_colon.endswith('"'):
                logger.info("Found unclosed string value after colon, fixing...")
                json_str += '"'
        
        last_char = json_str[-1] if json_str else ''
        if last_char == ',':
            logger.info("Last character is comma, removing it since JSON is truncated")
            json_str = json_str[:-1]
        
        while open_braces > close_braces:
            json_str += '}'
            close_braces += 1
            logger.info(f"Added closing brace, now {{: {open_braces}, }}: {close_braces}")
        
        while open_brackets > close_brackets:
            json_str += ']'
            close_brackets += 1
            logger.info(f"Added closing bracket, now [: {open_brackets}, ]: {close_brackets}")
        
        logger.info(f"Fixed JSON string length: {len(json_str)} (added {len(json_str) - original_len} chars)")
        logger.info(f"Fixed JSON preview: {json_str[:200]}...")
        
        return json_str

    def _parse_json_response(self, response: str) -> Optional[Dict]:
        logger.info(f"Starting JSON parsing, response length: {len(response)}")
        logger.info(f"Response preview: {response[:500]}")
        
        try:
            json_str = response.strip()
            
            if json_str.startswith("```json"):
                logger.info("Removing markdown json code block marker")
                json_str = json_str[7:]
            elif json_str.startswith("```"):
                logger.info("Removing markdown code block marker")
                json_str = json_str[3:]
            
            if json_str.endswith("```"):
                logger.info("Removing closing code block marker")
                json_str = json_str[:-3]
            
            json_str = json_str.strip()
            logger.info(f"After stripping markers, length: {len(json_str)}")
            
            first_brace = json_str.find("{")
            last_brace = json_str.rfind("}")
            
            if first_brace != -1 and last_brace != -1:
                logger.info(f"Extracting JSON between braces: positions {first_brace}-{last_brace}")
                json_str = json_str[first_brace:last_brace + 1]
            else:
                logger.warning("No braces found in response, trying direct parse")
            
            logger.info(f"Final JSON string to parse: {json_str[:200]}...")
            
            data = json.loads(json_str)
            logger.info(f"JSON parsing succeeded, keys: {list(data.keys())}")
            
            if "key_points" in data:
                logger.info(f"Extracted {len(data['key_points'])} key points")
            if "data_points" in data:
                logger.info(f"Extracted {len(data['data_points'])} data points")
            if "terms" in data:
                logger.info(f"Extracted {len(data['terms'])} terms")
            
            return data
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {str(e)}")
            logger.error(f"Error position: {e.pos}")
            logger.error(f"Raw response: {response}")
            
            try:
                logger.info("Attempt 1: Trying regex fallback to extract JSON")
                import re
                match = re.search(r'\{[\s\S]*\}', response)
                if match:
                    json_str = match.group()
                    logger.info(f"Regex extracted JSON length: {len(json_str)}")
                    
                    try:
                        data = json.loads(json_str)
                        logger.info("Successfully parsed JSON using regex fallback")
                        return data
                    except json.JSONDecodeError:
                        logger.info("Regex extracted JSON still invalid, trying fix...")
                        fixed_json = self._fix_truncated_json(json_str)
                        try:
                            data = json.loads(fixed_json)
                            logger.info("Successfully parsed JSON after truncation fix")
                            return data
                        except json.JSONDecodeError as fix_e:
                            logger.error(f"Truncation fix failed: {str(fix_e)}")
                else:
                    logger.error("Regex fallback failed - no JSON found")
            except Exception as regex_e:
                logger.error(f"Regex fallback failed: {str(regex_e)}")
            
            try:
                logger.info("Attempt 2: Trying partial JSON extraction")
                import re
                title_match = re.search(r'"title"\s*:\s*"([^"]+)"', response)
                key_points_match = re.findall(r'"id"\s*:\s*"([^"]+)"\s*,\s*"content"\s*:\s*"([^"]+)"', response)
                
                if title_match or key_points_match:
                    partial_data = {}
                    if title_match:
                        partial_data["title"] = title_match.group(1)
                        logger.info(f"Extracted title: {partial_data['title']}")
                    
                    if key_points_match:
                        partial_data["key_points"] = []
                        for kp_id, kp_content in key_points_match[:10]:
                            partial_data["key_points"].append({"id": kp_id, "content": kp_content})
                        logger.info(f"Extracted {len(partial_data['key_points'])} key points")
                    
                    partial_data["data_points"] = []
                    partial_data["terms"] = []
                    partial_data["structure"] = []
                    
                    logger.warning("Returning partial JSON data due to truncation")
                    return partial_data
            except Exception as partial_e:
                logger.error(f"Partial extraction failed: {str(partial_e)}")
            
            logger.error("All JSON parsing attempts failed")
            return None

    def _save_analysis_result(self, skeleton: Dict):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = "data/output"
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"analysis_result_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(skeleton, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Article analysis result saved to: {filepath}")
        print(f"  ✅ 文章分析结果已保存：{filename}")
        
        return filepath

    def analyze(self, article_content: str) -> Optional[Dict]:
        logger.info("=" * 50)
        logger.info("Starting article analysis to extract information skeleton")
        logger.info(f"Input content length: {len(article_content)} characters")
        logger.info(f"Input content preview: {article_content[:200]}")
        logger.info("=" * 50)
        
        prompt = SKELETON_PROMPT.format(article_content=article_content[:15000])
        
        response = self._call_glm_api(prompt)
        if not response:
            logger.error("Failed to get response from GLM API")
            return None
        
        logger.info(f"API response received, length: {len(response)}")
        
        skeleton = self._parse_json_response(response)
        if skeleton:
            logger.info(f"Successfully extracted information skeleton")
            logger.info(f"  Title: {skeleton.get('title', 'N/A')}")
            logger.info(f"  Key points: {len(skeleton.get('key_points', []))}")
            logger.info(f"  Data points: {len(skeleton.get('data_points', []))}")
            logger.info(f"  Terms: {len(skeleton.get('terms', []))}")
            
            self._save_analysis_result(skeleton)
            
            return skeleton
        
        logger.error("Failed to parse information skeleton from response")
        return None