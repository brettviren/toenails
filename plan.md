# Toenails: Hybrid AST and Semantic Search Tool

## Overview
**Toenails** is a command-line tool designed with optional TUI and Web UI for high-fidelity source code exploration. It combines structural analysis (using tree-sitter to model function calls and data access) with semantic search (using vector embeddings of code fragments). 

## Core Features
- **Graph Modeling**: Uses tree-sitter to build a graph of code relationships (function calls, class member read/write access).
- **Semantic Search**: Generates vector embeddings for code fragments (comments, signatures, bodies) to allow natural language querying.
- **Incremental Indexing**: Tracks file modification times and content hashes to efficiently update the index.
- **CLI Interface**: Built with `Click`, providing commands for indexing and searching.
- **TUI Interface**: Provides an interactive "fzf"-like experience for browsing search results (file, line, snippet).
- **Web UI**: A Flask-based web application for indexing, searching, and exploratory graph visualization.
- **LLM-Friendly Output**: Supports both human/LLM readable text and machine-readable JSON formats.

## Architecture Components
1.  **CLI (Click)**: Entry point for `index`, `find`, and `search` commands.
2.  **TUI**: Interactive result browser for terminal users.
3.  **Web Server (Flask)**: Provides the web interface and API.
4.  **Parser (tree-sitter)**: Extracts structural data and identifies code fragments.
5.  **Graph Store**: Manages relationships between code entities.
6.  **Vector Store**: Manages embeddings and similarity search.
7.  **Change Tracker**: Stores metadata (mtime, hashes) to coordinate incremental updates.

## Plan for a Plan (Refinement Tasks)
The following tasks are required to finalize the implementation details before development begins:

1.  **Define Vector Fragment Strategy**: Determine exact heuristics for splitting files into fragments (e.g., how to handle nested functions or class-level comments).
2.  **Graph Schema Specification**: Detail the properties for nodes (file path, line range, name) and edges (call, read, write).
3.  **Persistence Strategy**: Decide on storage backends (e.g., SQLite for metadata/graph, FAISS or Chroma for vectors).
4.  **CLI UX Design**: Define the exact output schemas for text and JSON results to ensure they meet LLM context requirements.
5.  **Incremental Logic Flow**: Map the exact state transitions for `--force`, `--force-graph`, and `--force-vector` flags.
6.  **TUI Library Investigation**: Evaluate libraries (e.g., `textual`, `pytermgui`) for the fzf-like interface.
7.  **Web Graph Visualization Investigation**: Evaluate frontend libraries (e.g., `Cytoscape.js`, `D3.js`, `Vis.js`) for interactive graph exploration.

## Development Roadmap
- [x] **Phase 0: Development tasks** (Tracked in Beads)
- [ ] **Phase 1: Project Scaffolding** (Click CLI setup, Pytest environment).
- [ ] **Phase 2: Structural Analysis** (Tree-sitter integration, graph construction).
- [ ] **Phase 3: Semantic Analysis** (Embedding generation, vector store integration).
- [ ] **Phase 4: State Management** (Hashing logic, mtime tracking, incremental index logic).
- [ ] **Phase 5: Search & Output** (Query implementation, JSON/Text formatters).
- [ ] **Phase 6: TUI Implementation** (Interactive browser for search results).
- [ ] **Phase 7: Web UI Development** (Flask backend, frontend components, graph visualization).
- [ ] **Phase 8: Quality Assurance** (Test coverage, performance benchmarking).
