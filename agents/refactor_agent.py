import logging
from typing import Any, Dict, List, Optional

from core.llm import make_llm

logger = logging.getLogger(__name__)

class RefactorAgent:
    def __init__(self, model_name: Optional[str] = None):
        self.llm = make_llm(model_name)
    
    def analyze_code(self, code_files: Dict[str, str], parsed_data: Dict[str, Any]) -> str:
        """Analyze code and suggest refactoring improvements"""
        try:
            # Analyze code quality issues
            issues = self._identify_code_issues(code_files, parsed_data)
            
            # Generate refactoring suggestions
            suggestions = self._generate_refactor_suggestions(issues, code_files)
            
            return suggestions
            
        except Exception as e:
            logger.error(f"Error analyzing code: {e}")
            return f"Error analyzing code: {e}"
    
    def _identify_code_issues(self, code_files: Dict[str, str], parsed_data: Dict[str, Any]) -> Dict[str, List]:
        """Identify potential code quality issues"""
        issues = {
            "long_functions": [],
            "large_classes": [],
            "duplicate_code": [],
            "complex_functions": [],
            "naming_issues": [],
            "missing_docs": [],
            "code_smells": []
        }
        
        for file_path, data in parsed_data.items():
            if isinstance(data, dict) and not data.get("error"):
                has_docstrings = data.get("language") == "python"
                # Functions plus class methods (named Class.method)
                callables = list(data.get("functions", []))
                for cls in data.get("classes", []):
                    callables += [{**m, "name": f"{cls['name']}.{m['name']}"} for m in cls.get("methods", [])]

                # Check for long functions (>50 lines)
                for func in callables:
                    if func.get("line_end", 0) - func.get("line_start", 0) > 50:
                        issues["long_functions"].append({
                            "file": file_path,
                            "function": func["name"],
                            "lines": func.get("line_end", 0) - func.get("line_start", 0)
                        })
                    
                    # Check for missing docstrings (only the Python parser extracts docstrings)
                    if has_docstrings and not func.get("docstring"):
                        issues["missing_docs"].append({
                            "file": file_path,
                            "function": func["name"],
                            "type": "function"
                        })
                    
                    # Check for complex parameter lists
                    if len(func.get("args", [])) > 5:
                        issues["complex_functions"].append({
                            "file": file_path,
                            "function": func["name"],
                            "parameter_count": len(func.get("args", []))
                        })
                
                # Check for large classes (>500 lines)
                for cls in data.get("classes", []):
                    if cls.get("line_end", 0) - cls.get("line_start", 0) > 500:
                        issues["large_classes"].append({
                            "file": file_path,
                            "class": cls["name"],
                            "lines": cls.get("line_end", 0) - cls.get("line_start", 0)
                        })
                    
                    # Check for missing class docstrings
                    if has_docstrings and not cls.get("docstring"):
                        issues["missing_docs"].append({
                            "file": file_path,
                            "class": cls["name"],
                            "type": "class"
                        })
        
        # Check for potential duplicate code (simplified)
        self._check_duplicate_code(code_files, issues)
        
        return issues
    
    def _check_duplicate_code(self, code_files: Dict[str, str], issues: Dict[str, List], window: int = 5):
        """Find 5-line blocks (stripped, >100 chars) that appear in more than one file. One hit per file pair."""
        first_seen = {}  # block -> file it first appeared in
        reported = set()
        for file_path, content in code_files.items():
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            for i in range(len(lines) - window + 1):
                block = "\n".join(lines[i:i + window])
                if len(block) <= 100:
                    continue
                other = first_seen.setdefault(block, file_path)
                pair = tuple(sorted((other, file_path)))
                if other != file_path and pair not in reported:
                    reported.add(pair)
                    issues["duplicate_code"].append({
                        "file1": pair[0],
                        "file2": pair[1],
                        "lines": window,
                        "content_preview": lines[i][:50] + "..."
                    })

    def _generate_refactor_suggestions(self, issues: Dict[str, List], code_files: Dict[str, str]) -> str:
        """Generate refactoring suggestions based on identified issues"""
        prompt = f"""
        You are a senior software engineer and code quality expert. Provide practical, actionable refactoring advice.
        
        Analyze the following code quality issues and provide specific refactoring suggestions:

        **Long Functions (>50 lines):**
        {self._format_issues(issues['long_functions'])}

        **Large Classes (>500 lines):**
        {self._format_issues(issues['large_classes'])}

        **Complex Functions (>5 parameters):**
        {self._format_issues(issues['complex_functions'])}

        **Missing Documentation:**
        {self._format_issues(issues['missing_docs'])}

        **Potential Duplicate Code:**
        {self._format_issues(issues['duplicate_code'])}

        **Project Overview:**
        - Total files: {len(code_files)}
        - Languages detected: {self._get_languages(code_files)}

        Please provide:
        1. **Priority Issues**: Most critical issues to address first
        2. **Specific Refactoring Suggestions**: Concrete steps for each issue type
        3. **Code Quality Improvements**: General recommendations
        4. **Architecture Recommendations**: High-level structural improvements
        5. **Best Practices**: Coding standards and patterns to adopt

        Format the response clearly with actionable recommendations.
        """
        
        response = self.llm.invoke(prompt)
        return response
    
    def _format_issues(self, issues: List[Dict]) -> str:
        """Format issues for display in prompt"""
        if not issues:
            return "None found"
        
        lines = []
        for issue in issues[:10]:  # Limit to first 10 issues
            name = issue.get("function") or issue.get("class")
            if name:
                detail = (f"{issue['lines']} lines" if "lines" in issue
                          else f"{issue['parameter_count']} parameters" if "parameter_count" in issue
                          else f"no docstring ({issue.get('type')})")
                lines.append(f"- {issue['file']}: {name} ({detail})")
            elif "file1" in issue:
                lines.append(f"- Duplicate between {issue['file1']} and {issue['file2']}")
            else:
                lines.append(f"- {issue}")
        
        return "\n".join(lines)
    
    def _get_languages(self, code_files: Dict[str, str]) -> str:
        """Get list of programming languages in the codebase"""
        extensions = set()
        for file_path in code_files.keys():
            if '.' in file_path:
                ext = file_path.split('.')[-1]
                extensions.add(ext)
        
        return ", ".join(sorted(extensions))