#!/usr/bin/env python3
"""
Analyze unused/rarely used imports using pydeps dependency data.

This script provides two types of analysis:
1. Module-level: Uses pydeps output to find rarely imported modules
2. Symbol-level: Uses AST to find imported symbols that are never used within a file

Usage:
    python analyze_unused_imports.py <package_path> [--threshold N] [--json] [--externals]

Examples:
    # Analyze pydeps package
    python analyze_unused_imports.py pydeps

    # Show modules imported by 2 or fewer other modules
    python analyze_unused_imports.py pydeps --threshold 2

    # Include external dependencies
    python analyze_unused_imports.py pydeps --externals

    # Output as JSON for programmatic use
    python analyze_unused_imports.py pydeps --json
"""

import ast
import json
import os
import subprocess
import sys
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional


def run_pydeps(package_path: str, include_externals: bool = False) -> Dict:
    """Run pydeps and return the dependency data as a dictionary."""
    cmd = [
        sys.executable, "-m", "pydeps",
        package_path,
        "--no-output",
        "--show-deps"
    ]
    if include_externals:
        cmd.append("--externals")

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(package_path)) or "."
    )

    # Parse the JSON output (skip any warnings)
    output = result.stdout

    # Find the start of the JSON
    json_start = output.find('{')
    if json_start == -1:
        raise RuntimeError(f"No JSON found in pydeps output: {result.stderr}")

    return json.loads(output[json_start:])


def analyze_module_import_frequency(deps_data: Dict) -> Dict[str, Dict]:
    """
    Analyze how frequently each module is imported by others.

    Returns a dict mapping module names to their import statistics.
    """
    results = {}

    for module_name, module_info in deps_data.items():
        if module_name == "__main__":
            continue

        imported_by = module_info.get("imported_by", [])
        imports = module_info.get("imports", [])

        results[module_name] = {
            "path": module_info.get("path"),
            "imported_by_count": len(imported_by),
            "imported_by": imported_by,
            "imports_count": len(imports),
            "imports": imports,
            "bacon": module_info.get("bacon", 0),
        }

    return results


def find_rarely_imported_modules(
    module_stats: Dict[str, Dict],
    threshold: int = 1,
    exclude_main: bool = True
) -> List[Tuple[str, Dict]]:
    """
    Find modules that are imported by few other modules (potential dead code).

    Args:
        module_stats: Output from analyze_module_import_frequency
        threshold: Maximum number of importers to be considered "rarely used"
        exclude_main: Exclude __main__ from the importer count

    Returns:
        List of (module_name, stats) tuples for rarely imported modules
    """
    rarely_used = []

    for module_name, stats in module_stats.items():
        imported_by = stats["imported_by"]

        if exclude_main:
            imported_by = [m for m in imported_by if m != "__main__"]

        if len(imported_by) <= threshold:
            stats_copy = stats.copy()
            stats_copy["effective_importers"] = imported_by
            rarely_used.append((module_name, stats_copy))

    # Sort by import count (ascending)
    rarely_used.sort(key=lambda x: len(x[1]["effective_importers"]))

    return rarely_used


def find_leaf_modules(module_stats: Dict[str, Dict]) -> List[Tuple[str, Dict]]:
    """
    Find leaf modules - modules that don't import any internal modules.
    These are often utility modules that could be candidates for removal
    if they're also rarely imported.
    """
    leaves = []

    for module_name, stats in module_stats.items():
        internal_imports = [
            imp for imp in stats["imports"]
            if imp.split('.')[0] == module_name.split('.')[0]
        ]
        if not internal_imports:
            leaves.append((module_name, stats))

    return leaves


class ImportUsageAnalyzer(ast.NodeVisitor):
    """AST visitor to find imported symbols and their usage within a file."""

    def __init__(self):
        self.imports: Dict[str, Set[str]] = defaultdict(set)  # module -> {symbols}
        self.from_imports: Dict[str, Set[str]] = defaultdict(set)  # module -> {symbols}
        self.used_names: Set[str] = set()
        self.import_aliases: Dict[str, str] = {}  # alias -> original

    def visit_Import(self, node):
        for alias in node.names:
            name = alias.asname or alias.name
            self.imports[alias.name].add(name)
            if alias.asname:
                self.import_aliases[alias.asname] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module:
            for alias in node.names:
                name = alias.asname or alias.name
                self.from_imports[node.module].add(name)
                if alias.asname:
                    self.import_aliases[alias.asname] = f"{node.module}.{alias.name}"
        self.generic_visit(node)

    def visit_Name(self, node):
        self.used_names.add(node.id)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        # Track attribute access like module.function
        if isinstance(node.value, ast.Name):
            self.used_names.add(node.value.id)
        self.generic_visit(node)

    def get_unused_imports(self) -> Dict[str, List[str]]:
        """Return dict of module -> list of unused imported symbols."""
        unused = defaultdict(list)

        # Check regular imports
        for module, names in self.imports.items():
            for name in names:
                if name not in self.used_names:
                    unused[module].append(name)

        # Check from imports
        for module, names in self.from_imports.items():
            for name in names:
                if name not in self.used_names:
                    unused[module].append(name)

        return dict(unused)


def analyze_file_unused_imports(file_path: str) -> Optional[Dict[str, List[str]]]:
    """Analyze a single Python file for unused imports."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            source = f.read()

        tree = ast.parse(source)
        analyzer = ImportUsageAnalyzer()
        analyzer.visit(tree)

        return analyzer.get_unused_imports()
    except (SyntaxError, UnicodeDecodeError) as e:
        return None


def analyze_package_unused_imports(package_path: str) -> Dict[str, Dict[str, List[str]]]:
    """Analyze all Python files in a package for unused imports."""
    results = {}

    package_dir = Path(package_path)
    if not package_dir.is_dir():
        package_dir = package_dir.parent

    for py_file in package_dir.rglob("*.py"):
        if "__pycache__" in str(py_file):
            continue

        unused = analyze_file_unused_imports(str(py_file))
        if unused:
            results[str(py_file)] = unused

    return results


def print_analysis_report(
    rarely_imported: List[Tuple[str, Dict]],
    unused_symbols: Dict[str, Dict[str, List[str]]],
    threshold: int,
    as_json: bool = False
):
    """Print a formatted analysis report."""

    if as_json:
        output = {
            "rarely_imported_modules": [
                {"module": name, **stats}
                for name, stats in rarely_imported
            ],
            "unused_imports_per_file": unused_symbols
        }
        print(json.dumps(output, indent=2, default=str))
        return

    print("=" * 70)
    print("IMPORT ANALYSIS REPORT")
    print("=" * 70)

    # Section 1: Rarely imported modules
    print(f"\n## Rarely Imported Modules (threshold: {threshold})")
    print("-" * 50)

    if rarely_imported:
        for module_name, stats in rarely_imported:
            importers = stats.get("effective_importers", stats["imported_by"])
            print(f"\n  {module_name}")
            print(f"    Path: {stats['path']}")
            print(f"    Imported by {len(importers)} module(s): {importers}")
            print(f"    Imports {stats['imports_count']} module(s)")
    else:
        print("  No rarely imported modules found.")

    # Section 2: Unused imports per file (AST analysis)
    print(f"\n## Unused Imports by File (AST Analysis)")
    print("-" * 50)

    if unused_symbols:
        for file_path, unused in unused_symbols.items():
            print(f"\n  {file_path}")
            for module, symbols in unused.items():
                for symbol in symbols:
                    print(f"    - {module}: {symbol}")
    else:
        print("  No unused imports found.")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total_rarely = len(rarely_imported)
    total_unused_files = len(unused_symbols)
    total_unused_imports = sum(
        sum(len(symbols) for symbols in unused.values())
        for unused in unused_symbols.values()
    )
    print(f"  Rarely imported modules: {total_rarely}")
    print(f"  Files with unused imports: {total_unused_files}")
    print(f"  Total unused import statements: {total_unused_imports}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze unused and rarely used imports in a Python package."
    )
    parser.add_argument(
        "package_path",
        help="Path to the Python package to analyze"
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=1,
        help="Maximum importers for a module to be considered 'rarely used' (default: 1)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    parser.add_argument(
        "--externals",
        action="store_true",
        help="Include external dependencies in analysis"
    )
    parser.add_argument(
        "--skip-ast",
        action="store_true",
        help="Skip AST-based unused import analysis"
    )

    args = parser.parse_args()

    try:
        # Run pydeps to get module-level dependencies
        deps_data = run_pydeps(args.package_path, args.externals)

        # Analyze module import frequency
        module_stats = analyze_module_import_frequency(deps_data)

        # Find rarely imported modules
        rarely_imported = find_rarely_imported_modules(
            module_stats,
            threshold=args.threshold
        )

        # Analyze unused imports per file (AST analysis)
        unused_symbols = {}
        if not args.skip_ast:
            unused_symbols = analyze_package_unused_imports(args.package_path)

        # Print report
        print_analysis_report(
            rarely_imported,
            unused_symbols,
            args.threshold,
            as_json=args.json
        )

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
