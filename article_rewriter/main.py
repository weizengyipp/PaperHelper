import logging
import os
import sys
import time

try:
    import yaml
except ImportError:
    print("错误：缺少PyYAML依赖，请安装：pip install PyYAML")
    sys.exit(1)

DEFAULT_CONFIG = {
    'glm_api': {
        'api_base': 'https://open.bigmodel.cn/api/paas/v4',
        'model_name': 'glm-4.5-air',
        'timeout': 180,
        'retry_times': 3
    },
    'similarity': {
        'global_threshold': 0.3,
        'sentence_threshold': 0.5,
        'min_segment_length': 10
    },
    'style': {
        'name': '科普风格',
        'description': '严谨通俗风格，适合学术内容科普转化'
    },
    'output': {
        'output_dir': 'data/output',
        'markdown': {
            'preserve_format': True,
            'title_style': 'h1',
            'paragraph_style': 'p'
        },
        'log_level': 'INFO',
        'log_file': 'logs/app.log'
    },
    'performance': {
        'max_processing_time_minutes': 15
    }
}

def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yaml')
    
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            print(f"✅ 配置文件加载成功：{config_path}")
            return config
        except Exception as e:
            print(f"警告：配置文件加载失败，使用默认配置：{str(e)}")
            return DEFAULT_CONFIG
    else:
        print(f"警告：配置文件不存在({config_path})，使用默认配置")
        return DEFAULT_CONFIG

def setup_logging(config: dict):
    log_level = config.get("output", {}).get("log_level", "INFO")
    log_file = config.get("output", {}).get("log_file", "logs/app.log")
    log_dir = os.path.dirname(log_file)
    
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8")
        ]
    )

def main():
    config = load_config()
    setup_logging(config)
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Article Rewriter MVP started")
    logger.info("=" * 60)
    logger.info(f"Python version: {sys.version}")
    logger.info(f"Working directory: {os.getcwd()}")
    logger.info(f"Configuration loaded - model: {config['glm_api']['model_name']}, timeout: {config['glm_api']['timeout']}s")
    logger.info(f"Similarity thresholds - global: {config['similarity']['global_threshold']:.0%}, sentence: {config['similarity']['sentence_threshold']:.0%}")
    
    try:
        logger.info("Importing modules...")
        from src.cli import CommandLineInterface
        logger.info("CommandLineInterface imported successfully")
        from src.analyzer import ArticleAnalyzer
        logger.info("ArticleAnalyzer imported successfully")
        from src.rewriter import ArticleRewriter
        logger.info("ArticleRewriter imported successfully")
        from src.validator import SimilarityValidator
        logger.info("SimilarityValidator imported successfully")
        from src.formatter import MarkdownFormatter
        logger.info("MarkdownFormatter imported successfully")
    except ImportError as e:
        logger.error(f"Failed to import modules: {str(e)}")
        print(f"\n依赖导入失败：{str(e)}")
        print("请确保已安装所有依赖包：")
        print("pip install requests beautifulsoup4")
        sys.exit(1)
    
    logger.info("Initializing modules...")
    cli = CommandLineInterface(config)
    logger.info("CommandLineInterface initialized")
    analyzer = ArticleAnalyzer(config)
    logger.info("ArticleAnalyzer initialized")
    rewriter = ArticleRewriter(config)
    logger.info("ArticleRewriter initialized")
    validator = SimilarityValidator(config)
    logger.info("SimilarityValidator initialized")
    formatter = MarkdownFormatter(config)
    logger.info("MarkdownFormatter initialized")
    
    cli.print_banner()
    
    logger.info("Checking for GLM_API_KEY environment variable...")
    api_key = os.environ.get("GLM_API_KEY")
    
    if not api_key:
        logger.info("GLM_API_KEY not found in environment, prompting user...")
        while True:
            print("\n请输入智普AI API密钥（可在 https://open.bigmodel.cn/ 获取）：")
            print("提示：API密钥格式类似 'xxxxxxxx.xxxxxx'，不是URL链接")
            api_key = input("> ").strip()
            
            if not api_key:
                print("❌ 错误：API密钥不能为空")
                logger.warning("API key input is empty")
                continue
            
            if api_key.startswith("http"):
                print("❌ 错误：您输入的是URL链接，请输入API密钥")
                logger.warning("User entered URL instead of API key")
                continue
            
            os.environ["GLM_API_KEY"] = api_key
            logger.info(f"API key provided and saved to environment (masked: {api_key[:8]}...)")
            print("✅ API密钥已保存，后续无需重复输入")
            break
    else:
        logger.info(f"GLM_API_KEY found in environment (masked: {api_key[:8]}...)")
        print(f"\n✅ 已检测到API密钥，跳过输入")
    
    style = config['style']['name']
    logger.info(f"Fixed style: {style}")
    print(f"\n📝 当前改写风格：{style}")
    
    while True:
        logger.info("Waiting for user input...")
        file_path = cli.get_local_file_path()
        if not file_path:
            logger.warning("User cancelled file input")
            continue
        
        logger.info(f"Selected input file: {file_path}")
        logger.info(f"File exists: {os.path.exists(file_path)}")
        logger.info(f"File size: {os.path.getsize(file_path) if os.path.exists(file_path) else 0} bytes")
        
        try:
            logger.info(f"Reading file: {file_path}")
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            logger.info(f"File read successfully, content length: {len(content)} characters")
            
            if len(content) < 100:
                cli.show_error("文件内容过短，请至少包含100个字符")
                logger.warning(f"File content too short: {len(content)} chars, minimum required: 100")
                continue
            
            logger.info(f"Content preview (first 200 chars): {content[:200]}")
            
        except FileNotFoundError:
            cli.show_error(f"文件不存在：{file_path}")
            logger.error(f"File not found: {file_path}")
            continue
        except UnicodeDecodeError as e:
            cli.show_error(f"文件编码错误，请确保文件为UTF-8编码：{str(e)}")
            logger.error(f"Unicode decode error for file {file_path}: {str(e)}")
            continue
        except Exception as e:
            cli.show_error(f"读取文件失败：{str(e)}")
            logger.error(f"Failed to read file: {file_path}, error: {str(e)}, type: {type(e).__name__}")
            continue
        start_time = time.time()
        
        try:
            cli.show_progress("1/4", "正在分析文章结构...")
            logger.info("=" * 60)
            logger.info("Step 1/4: Starting article analysis")
            logger.info("=" * 60)
            
            skeleton = analyzer.analyze(content)
            
            if not skeleton:
                cli.show_error("文章结构分析失败")
                logger.error("Failed to analyze article structure")
                continue
            
            logger.info(f"Analysis completed successfully")
            logger.info(f"  Title: {skeleton.get('title', 'N/A')[:50]}...")
            logger.info(f"  Key points: {len(skeleton.get('key_points', []))}")
            logger.info(f"  Data points: {len(skeleton.get('data_points', []))}")
            logger.info(f"  Terms: {len(skeleton.get('terms', []))}")
            cli.show_progress("1/4", f"分析完成（核心论点：{len(skeleton.get('key_points', []))}个）")
            
            cli.show_progress("2/4", "正在多轮对抗改写...")
            logger.info("=" * 60)
            logger.info("Step 2/4: Starting multi-round adversarial rewriting")
            logger.info("=" * 60)
            
            rewritten_content, rounds = rewriter.rewrite(skeleton, content, style, validator)
            
            logger.info(f"Rewriting completed in {rounds} rounds")
            logger.info(f"Original content length: {len(content)}")
            logger.info(f"Rewritten content length: {len(rewritten_content)}")
            cli.show_progress("2/4", f"改写完成（迭代{rounds}轮）")
            
            cli.show_progress("3/4", "正在相似度校验...")
            logger.info("=" * 60)
            logger.info("Step 3/4: Starting similarity validation")
            logger.info("=" * 60)
            
            similarity, duplicates = validator.validate(rewritten_content, content)
            
            logger.info(f"Validation completed")
            logger.info(f"  Global similarity: {similarity:.2%}")
            logger.info(f"  Duplicate segments: {len(duplicates)}")
            logger.info(f"  Threshold: {config['similarity']['global_threshold']:.0%}")
            cli.show_progress("3/4", f"校验完成（相似度：{similarity:.2%}）")
            
            if duplicates:
                logger.info(f"Top 5 duplicate segments:")
                for i, dup in enumerate(duplicates[:5]):
                    logger.info(f"  {i+1}. {dup}")
            
            cli.show_progress("4/4", "正在格式化输出...")
            logger.info("=" * 60)
            logger.info("Step 4/4: Starting formatting and output")
            logger.info("=" * 60)
            
            formatted_content = formatter.format(rewritten_content, skeleton)
            logger.info(f"Content formatted, length: {len(formatted_content)}")
            
            output_path = formatter.save(formatted_content)
            logger.info(f"Output saved to: {output_path}")
            cli.show_progress("4/4", f"输出完成（文件：{output_path}）")
            
            elapsed_time = time.time() - start_time
            cli.show_result(similarity, output_path, rounds, elapsed_time)
            
            logger.info("=" * 60)
            logger.info("TASK COMPLETED SUCCESSFULLY")
            logger.info("=" * 60)
            logger.info(f"  Input file: {file_path}")
            logger.info(f"  Output file: {output_path}")
            logger.info(f"  Style: {style}")
            logger.info(f"  Similarity: {similarity:.2%}")
            logger.info(f"  Rounds: {rounds}")
            logger.info(f"  Elapsed time: {elapsed_time:.2f} seconds")
            logger.info(f"  Status: {'PASS' if similarity <= config['similarity']['global_threshold'] else 'FAIL'}")
            logger.info("=" * 60)
            
        except Exception as e:
            cli.show_error(f"处理过程中发生错误：{str(e)}")
            logger.error(f"Error processing file {file_path}: {str(e)}", exc_info=True)
            elapsed_time = time.time() - start_time
            logger.info(f"Task failed after {elapsed_time:.2f} seconds")
        
        if not cli.ask_continue():
            logger.info("User chose to exit")
            break
    
    logger.info("=" * 60)
    logger.info("Article Rewriter MVP stopped")
    logger.info("=" * 60)
    print("\n感谢使用！")

if __name__ == "__main__":
    main()