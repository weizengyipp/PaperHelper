import json
import logging
import os
import requests
import time
from typing import Optional, Dict, Tuple

logger = logging.getLogger(__name__)

FIRST_ROUND_PROMPT = """你是专业的学术科普内容改写专家，本次为第一轮改写，引入外部资料检索增强。规则如下：
1. 基于检索到的相关资料，进一步丰富和深化文章内容；
2. 在保持核心信息不变的前提下，结合新资料优化表达方式；
3. 彻底重构全文句子结构、语序、叙事逻辑，禁止简单同义词替换；
4. 科普风格要求逻辑严谨、表述规范、通俗易懂，适合大众阅读；
5. 确保新增内容与原文信息不冲突，补充内容需注明来源；
6. 输出文章字数控制在{words_max}词以内，不要超过限制。

文章信息骨架：
{skeleton}

原文内容：
{original_content}

检索到的相关资料：
{retrieved_info}

请输出完整改写后的科普文章，结合检索资料优化内容。"""

SECOND_ROUND_PROMPT = """本次为第二轮对抗降重改写，仅针对标注的高重复片段进行优化，其余已合格内容完全保留，禁止改动。规则如下：
1. 坚守核心信息骨架，不修改任何事实、数据、术语、核心观点；
2. 对超标重复段落进行深度结构重构，拆解长句、重组逻辑、更换叙事角度，大幅降低与原文相似度；
3. 保证修复后内容与全文文风统一、衔接自然、无逻辑断层；
4. 杜绝句式复刻、浅层替换，必须实现语义表达方式完全差异化；
5. 科普风格要求逻辑严谨、表述规范、通俗易懂；
6. 输出文章字数控制在{words_max}词以内，不要超过限制。

文章信息骨架：
{skeleton}

当前改写内容：
{current_content}

超标片段清单（需要重点修改的高相似度段落）：
{duplicate_segments}

请输出完整改写后的科普文章，只修改超标片段，保留其余内容。"""

THIRD_ROUND_PROMPT = """本次为第三轮最终定稿润色优化，完成全文质量收敛。请根据检查意见进行修改。规则如下：
1. 通篇优化语句流畅度，消除AI写作机械感，贴合人工写作逻辑；
2. 依据检查意见修正事实错误、文法问题、逻辑漏洞；
3. 微调局部轻微重复语句，进一步压低整体相似度；
4. 统一全文文风，严格匹配科普风格要求；
5. 再次校验所有核心数据、论点、术语，确保零丢失、零错误；
6. 输出最终定稿版全文，逻辑连贯、表述自然、符合原创文章标准；
7. 输出文章字数控制在{words_max}词以内，不要超过限制。

当前改写内容：
{current_content}

文章检查意见：
{review_comments}

请输出最终定稿版完整科普文章。"""

ARTICLE_CHECK_PROMPT = """你是专业的文章审核专家，请对以下科普文章进行全面检查，并提出修改意见。检查内容包括：

1. **事实核查**：检查文章中的数据、引用、案例是否准确，是否存在错误或误导性信息；
2. **文法检查**：检查语法、拼写、标点、用词是否规范；
3. **逻辑检查**：检查文章结构、段落衔接、论证逻辑是否清晰连贯；
4. **科普准确性**：检查专业术语解释是否准确，是否符合科学事实；
5. **表达优化**：提出具体的语句优化建议，提升文章可读性。

请以结构化方式输出检查结果，包括问题描述和修改建议。

文章内容：
{content}

请输出详细的检查意见。"""

RETRIEVAL_PROMPT = """你是专业的资料检索助手，请根据以下文章主题和核心内容，检索并整理相关的科普资料、背景知识、最新研究进展等信息。要求：
1. 检索与文章主题相关的权威科普资料、学术论文摘要、专家观点；
2. 整理关键概念的通俗解释、相关案例和数据；
3. 提供可用于丰富文章内容的补充信息；
4. 输出格式清晰，便于后续改写使用。

文章主题：{title}

核心内容：
{key_points}

请输出检索到的相关资料，格式清晰，便于引用。"""


class ArticleRewriter:
    def __init__(self, config):
        self.config = config
        self.api_key = os.environ.get("GLM_API_KEY")
        self.api_base = config.get("glm_api", {}).get("api_base", "https://open.bigmodel.cn/api/paas/v4")
        self.model_name = config.get("glm_api", {}).get("model_name", "glm-4.5-air")
        self.timeout = config.get("glm_api", {}).get("timeout", 180)
        self.retry_times = config.get("glm_api", {}).get("retry_times", 3)
        self.similarity_threshold = config.get("similarity", {}).get("global_threshold", 0.3)
        self.sentence_threshold = config.get("similarity", {}).get("sentence_threshold", 0.5)
        self.min_duplicate_segments_for_second_round = config.get("similarity", {}).get("min_duplicate_segments_for_second_round", 5)
        self.max_rounds = 3
        self.output_dir = config.get("output", {}).get("output_dir", "data/output")
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"ArticleRewriter initialized - model: {self.model_name}, base: {self.api_base}, max_rounds: {self.max_rounds}, timeout: {self.timeout}, similarity_threshold: {self.similarity_threshold:.0%}")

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

    def _call_glm_api(self, prompt: str, round_name: str, max_tokens: int = 8192) -> Optional[str]:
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
            "temperature": 0.7,
            "max_tokens": max_tokens
        }

        self._save_prompt(prompt, round_name)

        logger.info("=" * 60)
        logger.info(f"GLM API CALL - {round_name}")
        logger.info("=" * 60)
        logger.info(f"Model: {self.model_name}")
        logger.info(f"Endpoint: {self.api_base}/chat/completions")
        logger.info(f"Temperature: {payload['temperature']}")
        logger.info(f"Max tokens: {payload['max_tokens']}")
        logger.info(f"Timeout: {self.timeout}s")
        logger.info(f"Retry times: {self.retry_times}")
        logger.info(f"Prompt length: {len(prompt)} characters")
        logger.info(f"Prompt preview: {prompt[:500]}...")

        print(f"\n  ⏳ 正在调用智普AI API ({round_name})... 请稍候（预计需要10-30秒）")

        session = requests.Session()
        session.trust_env = True
        
        current_timeout = self.timeout

        for attempt in range(self.retry_times + 1):
            try:
                logger.info(f"API request attempt {attempt + 1}/{self.retry_times + 1}, timeout={current_timeout}s")
                if attempt > 0:
                    print(f"    第 {attempt + 1} 次重试... (超时时间: {current_timeout}秒)")
                else:
                    print(f"    第 {attempt + 1} 次请求... (超时时间: {current_timeout}秒)")
                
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
                                logger.info(f"GLM API call succeeded for {round_name} (attempt {attempt + 1})")
                                return content
                            else:
                                logger.error(f"GLM API returned empty content for {round_name}")
                        else:
                            logger.error(f"Message structure invalid for {round_name}: {choice}")
                    else:
                        logger.error(f"No choices in response for {round_name}: {result}")
                else:
                    logger.error(f"API error for {round_name}: status={response.status_code}, body={response.text}")
                    
                    response.raise_for_status()
                    
            except requests.exceptions.Timeout:
                logger.error(f"GLM API call timed out for {round_name} (attempt {attempt + 1}), timeout={current_timeout}s")
                if attempt < self.retry_times:
                    current_timeout += 30
                    logger.info(f"Retrying... ({attempt + 1}/{self.retry_times}), new timeout={current_timeout}s")
            except requests.exceptions.ProxyError:
                logger.error(f"GLM API proxy error for {round_name} (attempt {attempt + 1}), disabling proxy")
                session.trust_env = False
                if attempt < self.retry_times:
                    logger.info(f"Retrying without proxy... ({attempt + 1}/{self.retry_times})")
            except Exception as e:
                logger.error(f"GLM API call failed for {round_name} (attempt {attempt + 1}): {str(e)}")
                logger.error(f"Exception type: {type(e).__name__}")
                if attempt < self.retry_times:
                    logger.info(f"Retrying... ({attempt + 1}/{self.retry_times})")
        
        logger.error(f"All GLM API attempts failed for {round_name}")
        return None

    def _save_round_content(self, content: str, round_num: int, round_name: str):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"round{round_num}_{round_name}_{timestamp}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 第{round_num}轮改写 - {round_name}\n\n")
            f.write(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"内容长度：{len(content)} 字符\n\n")
            f.write("---\n\n")
            f.write(content)
        
        logger.info(f"Round {round_num} content saved to: {filepath}")
        print(f"  ✅ 第{round_num}轮改写内容已保存：{filename}")
        
        return filepath
    
    def _save_prompt(self, prompt: str, round_name: str):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"prompt_{round_name}_{timestamp}.txt"
        filepath = os.path.join(self.output_dir, filename)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"=== {round_name} ===\n")
            f.write(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Prompt长度：{len(prompt)} 字符\n")
            f.write("=" * 60 + "\n\n")
            f.write(prompt)
        
        logger.info(f"Prompt for {round_name} saved to: {filepath}")
        print(f"  📝 发送给大模型的Prompt已保存：{filename}")
        
        return filepath

    def _format_skeleton(self, skeleton: Dict) -> str:
        key_points = "\n".join([f"- {kp['content']}" for kp in skeleton.get("key_points", [])])
        data_points = "\n".join([f"- {dp['content']}" for dp in skeleton.get("data_points", [])])
        terms = "\n".join([f"- {t['content']}" for t in skeleton.get("terms", [])])
        
        formatted = f"""标题：{skeleton.get('title', '')}

核心论点：
{key_points}

关键数据：
{data_points}

专业术语：
{terms}"""
        logger.info(f"Formatted skeleton length: {len(formatted)}")
        return formatted

    def _save_retrieval_result(self, retrieved_info: str, retrieval_round: int):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"retrieval_result_round{retrieval_round}_{timestamp}.txt"
        filepath = os.path.join(self.output_dir, filename)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 检索结果 - 第{retrieval_round}次检索\n\n")
            f.write(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"检索结果长度：{len(retrieved_info)} 字符\n\n")
            f.write("---\n\n")
            f.write(retrieved_info)
        
        logger.info(f"Retrieval result saved to: {filepath}")
        print(f"  ✅ 检索结果已保存：{filename}")
        
        return filepath

    def _retrieve_relevant_info(self, skeleton: Dict, retrieval_round: int = 1) -> str:
        logger.info("=" * 50)
        logger.info(f"Starting information retrieval (round {retrieval_round})")
        logger.info("=" * 50)
        
        title = skeleton.get("title", "")
        key_points = "\n".join([f"- {kp['content']}" for kp in skeleton.get("key_points", [])])
        
        prompt = RETRIEVAL_PROMPT.format(
            title=title,
            key_points=key_points
        )
        
        round_name = f"retrieval_round{retrieval_round}"
        print(f"\n  🔍 正在检索相关资料（第{retrieval_round}次检索）...")
        response = self._call_glm_api(prompt, round_name)
        
        if response:
            logger.info(f"Retrieval completed successfully, result length: {len(response)}")
            logger.info(f"Retrieved info full content: {response}")
            
            self._save_retrieval_result(response, retrieval_round)
            
            return response
        
        logger.warning(f"Retrieval {retrieval_round} failed, proceeding without additional info")
        return ""

    def _calculate_words_max(self, original_content: str) -> int:
        word_count = len(original_content.replace("\n", "").replace(" ", ""))
        words_max = word_count + 300
        logger.info(f"Original content word count: {word_count}, words_max: {words_max}")
        return words_max

    def first_round_rewrite(self, skeleton: Dict, original_content: str, retrieved_info: str) -> Optional[str]:
        logger.info("=" * 50)
        logger.info("Starting first round: retrieval-enhanced rewriting")
        logger.info(f"Original content length: {len(original_content)}")
        logger.info(f"Retrieved info length: {len(retrieved_info) if retrieved_info else 0}")
        logger.info("=" * 50)
        
        words_max = self._calculate_words_max(original_content)
        
        prompt = FIRST_ROUND_PROMPT.format(
            skeleton=self._format_skeleton(skeleton),
            original_content=original_content[:15000],
            retrieved_info=retrieved_info if retrieved_info else "无额外资料",
            words_max=words_max
        )
        
        response = self._call_glm_api(prompt, "first_round_retrieval_enhanced")
        if response:
            logger.info(f"First round rewrite completed successfully, result length: {len(response)}")
            self._save_round_content(response, 1, "retrieval_enhanced")
            return response
        
        logger.error("First round rewrite failed")
        return None

    def second_round_rewrite(self, skeleton: Dict, current_content: str, duplicate_segments: str, words_max: int) -> Optional[str]:
        logger.info("=" * 50)
        logger.info("Starting second round: targeted repair of high-similarity fragments")
        logger.info(f"Current content length: {len(current_content)}")
        logger.info(f"Duplicate segments: {len(duplicate_segments.split(chr(10))) if duplicate_segments else 0}")
        logger.info(f"Similarity threshold: {self.similarity_threshold:.0%}")
        logger.info(f"Words max: {words_max}")
        logger.info("=" * 50)
        
        prompt = SECOND_ROUND_PROMPT.format(
            skeleton=self._format_skeleton(skeleton),
            current_content=current_content[:15000],
            duplicate_segments=duplicate_segments,
            words_max=words_max
        )
        
        response = self._call_glm_api(prompt, "second_round_targeted_repair")
        if response:
            logger.info(f"Second round rewrite completed successfully, result length: {len(response)}")
            self._save_round_content(response, 2, "targeted_repair")
            return response
        
        logger.error("Second round rewrite failed")
        return None

    def _check_article(self, content: str) -> Optional[str]:
        logger.info("=" * 50)
        logger.info("Starting article review check")
        logger.info(f"Content length for review: {len(content)}")
        logger.info("=" * 50)
        
        prompt = ARTICLE_CHECK_PROMPT.format(
            content=content[:15000]
        )
        
        print(f"\n  📋 正在检查文章质量...")
        response = self._call_glm_api(prompt, "article_review_check", max_tokens=4096)
        
        if response:
            logger.info(f"Article review check completed successfully, result length: {len(response)}")
            logger.info(f"Review comments: {response}")
            
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"review_comments_{timestamp}.txt"
            filepath = os.path.join(self.output_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"# 文章检查意见\n\n")
                f.write(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"检查内容长度：{len(content)} 字符\n\n")
                f.write("---\n\n")
                f.write(response)
            logger.info(f"Review comments saved to: {filepath}")
            print(f"  ✅ 文章检查意见已保存：{filename}")
            
            return response
        
        logger.warning("Article review check failed, proceeding without review comments")
        return ""

    def third_round_rewrite(self, skeleton: Dict, current_content: str, words_max: int, validator=None) -> Optional[str]:
        logger.info("=" * 50)
        logger.info("Starting third round: final quality convergence and polishing")
        logger.info(f"Current content length: {len(current_content)}")
        logger.info(f"Words max: {words_max}")
        logger.info("=" * 50)
        
        review_comments = self._check_article(current_content)
        
        prompt = THIRD_ROUND_PROMPT.format(
            current_content=current_content[:15000],
            review_comments=review_comments if review_comments else "无检查意见",
            words_max=words_max
        )
        
        response = self._call_glm_api(prompt, "third_round_final_polish")
        if response:
            logger.info(f"Third round rewrite completed successfully, result length: {len(response)}")
            
            if validator:
                similarity_between_versions, _ = validator.validate(response, current_content, "third_round_version_compare")
                logger.info(f"Similarity between pre-polish and post-polish versions: {similarity_between_versions:.2%}")
                print(f"\n  📊 润色前后版本相似度：{similarity_between_versions:.2%}")
                
            
            self._save_round_content(response, 3, "final_polish")
            return response
        
        logger.error("Third round rewrite failed")
        return None

    def rewrite(self, skeleton: Dict, original_content: str, style: str, validator=None) -> Tuple[str, int]:
        logger.info("=" * 50)
        logger.info("Starting multi-round adversarial rewriting (3 rounds)")
        logger.info(f"Style: {style}")
        logger.info(f"Original content length: {len(original_content)}")
        logger.info(f"Skeleton key points: {len(skeleton.get('key_points', []))}")
        logger.info(f"Similarity threshold: {self.similarity_threshold:.0%}")
        logger.info("=" * 50)
        
        rounds_completed = 0
        words_max = self._calculate_words_max(original_content)
        
        retrieved_info = self._retrieve_relevant_info(skeleton, retrieval_round=1)
        
        current_content = self.first_round_rewrite(skeleton, original_content, retrieved_info)
        rounds_completed = 1
        
        if not current_content:
            logger.error("First round failed, aborting rewriting")
            return original_content, rounds_completed
        
        if validator:
            similarity, duplicates = validator.validate(current_content, original_content, "after_first_round")
            logger.info(f"After first round - similarity: {similarity:.2%}, duplicates: {len(duplicates)}")
            logger.info(f"Similarity threshold: {self.similarity_threshold:.0%}")
            logger.info(f"Min duplicate segments for second round: {self.min_duplicate_segments_for_second_round}")
            
            if len(duplicates) >= self.min_duplicate_segments_for_second_round:
                duplicate_segments = "\n".join([f"{i+1}. {seg}" for i, seg in enumerate(duplicates[:10])])
                logger.info(f"Starting second round with {len(duplicates)} duplicate segments (>= {self.min_duplicate_segments_for_second_round})")
                print(f"\n  🔧 第二轮：检测到 {len(duplicates)} 个高重复片段，进行针对性修复...")
                
                current_content = self.second_round_rewrite(skeleton, current_content, duplicate_segments, words_max)
                rounds_completed = 2
                
                if current_content:
                    similarity, duplicates = validator.validate(current_content, original_content, "after_second_round")
                    logger.info(f"After second round - similarity: {similarity:.2%}, duplicates: {len(duplicates)}")
            else:
                logger.info(f"Skipping second round - only {len(duplicates)} duplicate segments (< {self.min_duplicate_segments_for_second_round} threshold)")
                print(f"\n  ⏭️ 跳过第二轮：重复片段数量({len(duplicates)})低于阈值({self.min_duplicate_segments_for_second_round})，直接进入第三轮")
        
        if validator:
            similarity, _ = validator.validate(current_content, original_content, "before_third_round_decision")
            logger.info(f"Checking similarity before third round: {similarity:.2%}")
            
            if similarity <= self.similarity_threshold:
                logger.info(f"Similarity {similarity:.2%} <= threshold {self.similarity_threshold:.0%}, proceeding to quality polishing with review")
                current_content = self.third_round_rewrite(skeleton, current_content, words_max, validator)
                rounds_completed = 3
            else:
                logger.info(f"Similarity {similarity:.2%} > threshold {self.similarity_threshold:.0%}, retrieving more information")
                additional_info = self._retrieve_relevant_info(skeleton, retrieval_round=2)
                
                if additional_info:
                    retrieved_info += "\n\n=== 补充检索资料 ===\n\n" + additional_info
                
                logger.info(f"Starting enhanced rewriting with additional retrieved info")
                current_content = self.first_round_rewrite(skeleton, original_content, retrieved_info)
                rounds_completed = 3
                
                if current_content and validator:
                    similarity, duplicates = validator.validate(current_content, original_content, "after_enhanced_first_round")
                    logger.info(f"After enhanced first round - similarity: {similarity:.2%}, duplicates: {len(duplicates)}")
                    
                    if similarity > self.similarity_threshold and len(duplicates) > 0:
                        duplicate_segments = "\n".join([f"{i+1}. {seg}" for i, seg in enumerate(duplicates[:10])])
                        current_content = self.second_round_rewrite(skeleton, current_content, duplicate_segments, words_max)
                        rounds_completed = 3
                    
                    current_content = self.third_round_rewrite(skeleton, current_content, words_max, validator)
                    rounds_completed = 3
        
        if validator:
            final_similarity, _ = validator.validate(current_content, original_content)
            logger.info(f"Final similarity after all rounds: {final_similarity:.2%}")
            logger.info(f"Total rounds completed: {rounds_completed}")
            logger.info(f"Similarity threshold: {self.similarity_threshold:.0%}")
        
        return current_content, rounds_completed