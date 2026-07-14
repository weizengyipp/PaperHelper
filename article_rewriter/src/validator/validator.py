import logging
import re
import time
import os
from collections import Counter
from typing import Tuple, List

logger = logging.getLogger(__name__)


class SimilarityValidator:
    def __init__(self, config):
        self.config = config
        self.global_threshold = config.get("similarity", {}).get("global_threshold", 0.3)
        self.sentence_threshold = config.get("similarity", {}).get("sentence_threshold", 0.5)
        self.min_segment_length = config.get("similarity", {}).get("min_segment_length", 10)
        logger.info(f"SimilarityValidator initialized - global_threshold: {self.global_threshold}, sentence_threshold: {self.sentence_threshold}, min_segment_length: {self.min_segment_length}")

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'([。！？；\n]+)', text)
        result = []
        for i in range(0, len(sentences), 2):
            sentence = (sentences[i] + sentences[i+1] if i+1 < len(sentences) else sentences[i]).strip()
            if len(sentence) >= self.min_segment_length:
                result.append(sentence)
        logger.info(f"Split {len(text)} chars into {len(result)} sentences")
        return result

    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]

    def _calculate_levenshtein_similarity(self, text1: str, text2: str) -> float:
        max_len = max(len(text1), len(text2))
        if max_len == 0:
            return 0.0
        distance = self._levenshtein_distance(text1, text2)
        similarity = 1 - (distance / max_len)
        return similarity

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        words1 = set(text1)
        words2 = set(text2)
        if not words1 and not words2:
            return 0.0
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0

    def _save_validation_result(self, rewritten_text: str, original_text: str, global_similarity: float, all_similarities: List[float], duplicate_segments: List[str], round_name: str = ""):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = "data/output"
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"similarity_result_{round_name}_{timestamp}.txt" if round_name else f"similarity_result_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 相似度检查结果\n\n")
            f.write(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"检查轮次：{round_name if round_name else '未知'}\n")
            f.write(f"改写后文本长度：{len(rewritten_text)} 字符\n")
            f.write(f"原文文本长度：{len(original_text)} 字符\n\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("## 全局相似度\n")
            f.write(f"综合相似度：{global_similarity:.2%}\n")
            f.write(f"合格阈值：{self.global_threshold:.0%}\n")
            f.write(f"判定结果：{'✅ 合格' if global_similarity <= self.global_threshold else '❌ 不合格'}\n\n")
            
            f.write("## 句子级相似度统计\n")
            f.write(f"总句子数：{len(all_similarities)}\n")
            f.write(f"平均相似度：{sum(all_similarities) / len(all_similarities):.2%}\n")
            f.write(f"最高相似度：{max(all_similarities):.2%}\n")
            f.write(f"最低相似度：{min(all_similarities):.2%}\n\n")
            
            f.write("## 重复片段清单\n")
            f.write(f"超标片段数量：{len(duplicate_segments)}\n")
            if duplicate_segments:
                f.write("\n".join([f"{i+1}. {seg}" for i, seg in enumerate(duplicate_segments)]))
            else:
                f.write("无超标片段\n")
        
        logger.info(f"Similarity validation result saved to: {filepath}")
        print(f"  ✅ 相似度检查结果已保存：{filename}")
        
        return filepath

    def validate(self, rewritten_text: str, original_text: str, round_name: str = "") -> Tuple[float, List[str]]:
        logger.info("=" * 50)
        logger.info("Starting similarity validation")
        logger.info(f"Round: {round_name if round_name else 'unknown'}")
        logger.info(f"Rewritten text length: {len(rewritten_text)}")
        logger.info(f"Original text length: {len(original_text)}")
        logger.info("=" * 50)
        
        rewritten_sentences = self._split_sentences(rewritten_text)
        original_sentences = self._split_sentences(original_text)
        
        logger.info(f"Rewritten sentences: {len(rewritten_sentences)}")
        logger.info(f"Original sentences: {len(original_sentences)}")
        
        if not rewritten_sentences or not original_sentences:
            logger.warning("Empty sentences list, returning default similarity")
            return 0.0, []
        
        all_similarities = []
        duplicate_segments = []
        
        for idx, rewrite_sent in enumerate(rewritten_sentences):
            max_sim = 0.0
            matched_original = ""
            
            for orig_sent in original_sentences:
                lev_sim = self._calculate_levenshtein_similarity(rewrite_sent, orig_sent)
                jacc_sim = self._jaccard_similarity(rewrite_sent, orig_sent)
                
                combined_sim = 0.6 * lev_sim + 0.4 * jacc_sim
                
                if combined_sim > max_sim:
                    max_sim = combined_sim
                    matched_original = orig_sent
            
            all_similarities.append(max_sim)
            
            if max_sim >= self.sentence_threshold:
                segment_info = f"原文: {matched_original[:50]}... -> 改写: {rewrite_sent[:50]}... (相似度: {max_sim:.2%})"
                duplicate_segments.append(segment_info)
                logger.warning(f"High similarity segment found: {segment_info}")
            
            if idx < 5 or (idx + 1) % 20 == 0:
                logger.info(f"Sentence {idx + 1}: similarity = {max_sim:.2%}")
        
        if all_similarities:
            global_similarity = sum(all_similarities) / len(all_similarities)
        else:
            global_similarity = 0.0
        
        self._save_validation_result(rewritten_text, original_text, global_similarity, all_similarities, duplicate_segments, round_name)
        
        logger.info("=" * 50)
        logger.info(f"Similarity validation completed")
        logger.info(f"Global similarity: {global_similarity:.2%}")
        logger.info(f"Duplicate segments count: {len(duplicate_segments)}")
        logger.info(f"Threshold check: {'PASS' if global_similarity <= self.global_threshold else 'FAIL'} (threshold: {self.global_threshold:.0%})")
        logger.info("=" * 50)
        
        return global_similarity, duplicate_segments

    def is_acceptable(self, similarity: float) -> bool:
        result = similarity <= self.global_threshold
        logger.info(f"Acceptability check: similarity={similarity:.2%}, threshold={self.global_threshold:.0%}, result={result}")
        return result