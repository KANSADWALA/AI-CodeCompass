import logging
from typing import Any, Dict, List, Optional

from core.graph_workflow import is_test_path
from core.llm import make_llm
from core.ranking import folder_overview, more, top, top_dependencies

logger = logging.getLogger(__name__)

class DocumentationGenerator:
    def __init__(self, model_name: Optional[str] = None):
        self.llm = make_llm(model_name)
    
    def generate_documentation(self, code_files: Dict[str, str], parsed_data: Dict[str, Any]) -> str:
        """Generate comprehensive documentation for the codebase"""
        try:
            # Analyze codebase for documentation
            doc_structure = self._analyze_for_documentation(code_files, parsed_data)
            
            # Generate different sections
            readme = self._generate_readme(doc_structure)
            api_docs = self._generate_api_documentation(doc_structure)
            
            # Combine documentation
            return f"# Project Documentation\n\n{readme}\n\n{api_docs}\n"
            
        except Exception as e:
            logger.error(f"Error generating documentation: {e}")
            return f"Error generating documentation: {e}"
    
    def _analyze_for_documentation(self, code_files: Dict[str, str], parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze codebase structure for documentation generation"""
        structure = {
            "project_name": self._infer_project_name(code_files),
            "main_modules": [],
            "classes": [],
            "functions": [],
            "dependencies": set(),
            "file_structure": {}
        }
        
        for file_path, data in parsed_data.items():
            if isinstance(data, dict) and not data.get("error"):
                # Collect classes with their methods
                for cls in data.get("classes", []):
                    cls_info = {
                        "name": cls["name"],
                        "file": file_path,
                        "docstring": cls.get("docstring"),
                        "methods": cls.get("methods", []),
                        "line_start": cls.get("line_start")
                    }
                    structure["classes"].append(cls_info)
                
                # Collect standalone functions
                for func in data.get("functions", []):
                    func_info = {
                        "name": func["name"],
                        "file": file_path,
                        "args": func.get("args", []),
                        "docstring": func.get("docstring"),
                        "line_start": func.get("line_start")
                    }
                    structure["functions"].append(func_info)
                
                # Collect dependencies
                for imp in data.get("imports", []):
                    if imp.get("module"):
                        structure["dependencies"].add(imp["module"])
                
                # File structure
                structure["file_structure"][file_path] = {
                    "language": data.get("language"),
                    "lines": data.get("lines", 0),
                    "functions": len(data.get("functions", [])),
                    "classes": len(data.get("classes", []))
                }
        
        structure["dependencies"] = top_dependencies(parsed_data)  # most-imported first, not set order
        return structure
    
    def _generate_readme(self, structure: Dict[str, Any]) -> str:
        """Generate README.md content"""
        prompt = f"""
        Generate a comprehensive README.md for a project with the following structure:

        **Project Name:** {structure['project_name']}

        **File Structure:**
        {self._format_file_structure(structure['file_structure'])}

        **Key Dependencies:** {', '.join(structure['dependencies'][:15])}

        **Classes Found:** {len(structure['classes'])}
        **Functions Found:** {len(structure['functions'])}

        Generate a README.md that includes:
        1. Project title and description
        2. Installation instructions
        3. Usage examples
        4. Project structure overview
        5. API reference (brief)
        6. Contributing guidelines

        Make it professional and informative.
        """
        
        response = self.llm.invoke(prompt)
        return response
    
    def _generate_api_documentation(self, structure: Dict[str, Any]) -> str:
        """Generate API documentation"""
        if not structure["classes"] and not structure["functions"]:
            return "## API Documentation\n\nNo public API found in the codebase."
        
        prompt = f"""
        You are a technical writer creating API documentation.
        
        Generate API documentation for the following code elements:

        **Classes:**
        {self._format_classes_for_docs(structure['classes'])}

        **Functions:**
        {self._format_functions_for_docs(structure['functions'])}

        Create clear API documentation with:
        1. Class descriptions and methods
        2. Function signatures and descriptions
        3. Parameter descriptions
        4. Return value descriptions
        5. Usage examples where appropriate

        Use proper markdown formatting.
        """
        
        response = self.llm.invoke(prompt)
        return f"## API Documentation\n\n{response}"
    
    def _infer_project_name(self, code_files: Dict[str, str]) -> str:
        """Infer project name from files"""
        # Look for setup.py, package.json, etc.
        for file_path in code_files:
            if "setup.py" in file_path:
                return "Python Project"
            elif "package.json" in file_path:
                return "JavaScript/Node.js Project"
            elif "pom.xml" in file_path:
                return "Java Maven Project"
            elif "Cargo.toml" in file_path:
                return "Rust Project"
        
        return "Code Project"
    
    def _format_file_structure(self, file_structure: Dict[str, Any]) -> str:
        """Most central files first; a folder overview when the repo is big."""
        score = {p: info.get("functions", 0) + 2 * info.get("classes", 0) - (5 if is_test_path(p) else 0)
                 for p, info in file_structure.items()}
        shown, left = top(file_structure, 25, key=lambda p: (score[p], -p.count("/")))
        lines = [f"- {p} ({file_structure[p].get('language', 'unknown')}, {file_structure[p].get('lines', 0)} lines)"
                 for p in shown]
        overview = f"Folders:\n{folder_overview(file_structure)}\n\nKey files:\n" if left else ""
        return overview + "\n".join(lines) + more(left, "files")

    def _format_classes_for_docs(self, classes: List[Dict]) -> str:
        """Biggest non-test classes first."""
        if not classes:
            return "None"
        shown, left = top(classes, 15, key=lambda c: (not is_test_path(c["file"]), len(c.get("methods", []))))
        lines = []
        for cls in shown:
            methods = ", ".join(m["name"] for m in cls.get("methods", [])[:8])
            lines.append(f"- {cls['name']} (in {cls['file']}): methods: {methods}")
        return "\n".join(lines) + more(left, "classes")

    def _format_functions_for_docs(self, functions: List[Dict]) -> str:
        """Public, non-test functions first, documented ones before undocumented."""
        if not functions:
            return "None"
        shown, left = top(functions, 20, key=lambda f: (not is_test_path(f["file"]), not f["name"].startswith("_"),
                                                         bool(f.get("docstring")), len(f.get("args", []))))
        lines = [f"- {f['name']}({', '.join(f.get('args', []))}) in {f['file']}" for f in shown]
        return "\n".join(lines) + more(left, "functions")
