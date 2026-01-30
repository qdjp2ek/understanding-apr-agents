# T3: Agent Unique Strengths by Tier (LLM-Derived)

LLM-derived summaries characterizing the bug types and frameworks uniquely solved by each agent per difficulty tier.

<a id="gpt4o-strengths"></a>
## GPT-4o Backbone

### Easy Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| Agentless + GPT-4o (11) | Edge case handling, initialization bugs, unhandled null/None values, boundary conditions, framework-specific API issues. Frameworks: Django, matplotlib, sympy, scikit-learn, requests. |
| MASAI + GPT-4o (4) | Configuration bugs, boundary conditions, API behavior at edge cases. Frameworks: sympy, pylint, pytest. |
| SWE-agent + GPT-4o (4) | Multi-component interaction bugs, complex framework internals, intricate code paths. Frameworks: Django, pytest. |
| OpenHands + GPT-4o (3) | Type system edge cases, user workflow inconsistencies, object hierarchies. Frameworks: matplotlib, Sphinx. |

### Moderate Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| Agentless + GPT-4o (22) | API inconsistencies, configuration propagation, cross-component interactions, framework internals. Frameworks: Django, matplotlib, scikit-learn, astropy, pytest, sympy, Sphinx, xarray. |
| MASAI + GPT-4o (16) | Multi-layered framework bugs, edge cases with empty/boundary data, cross-library compatibility. Frameworks: Django, Sphinx, sympy, scikit-learn, matplotlib, xarray. |
| OpenHands + GPT-4o (8) | Object-oriented edge cases, framework internals, inheritance patterns, type system interactions. Frameworks: matplotlib, astropy, sympy, Django, xarray, Sphinx. |
| SWE-agent + GPT-4o (3) | Asynchronous programming patterns, intricate conditional logic flows, framework internals. Frameworks: Django, pylint, scikit-learn. |

---

<a id="claude35-strengths"></a>
## Claude 3.5 Sonnet Backbone

### Easy Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| OpenHands + Claude 3.5 (12) | Code generation bugs, serialization issues, type handling, API boundaries. Frameworks: Django, Sphinx, sympy, requests. |
| Agentless + Claude 3.5 (8) | Attribute/property access bugs, data flow tracing, object state management. Frameworks: Django, matplotlib, scikit-learn. |
| AutoCodeRover + Claude 3.5 (5) | Boundary conditions, mathematical/logical edge cases, framework internals. Frameworks: Django, sympy, Sphinx. |
| SWE-agent + Claude 3.5 (2) | API behavioral inconsistencies, state management. Frameworks: Django, matplotlib. |

### Moderate Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| OpenHands + Claude 3.5 (22) | Mathematical/symbolic computation, complex edge cases, string/quote handling, query construction. Frameworks: Django, sympy, astropy, matplotlib, xarray. |
| Agentless + Claude 3.5 (16) | Parameter propagation failures, type system/data consistency, permission/constraint validation. Frameworks: Django, astropy, Sphinx, xarray, matplotlib, scikit-learn. |
| AutoCodeRover + Claude 3.5 (8) | Data structure edge cases, API boundary violations, inheritance/lifecycle bugs. Frameworks: Django, astropy, xarray, sympy. |
| SWE-agent + Claude 3.5 (4) | API behavioral inconsistencies, architectural edge cases, data preservation. Frameworks: Django, matplotlib, xarray, sympy. |

### Hard Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| OpenHands + Claude 3.5 (4) | API consistency, data format parsing, migration optimization, complex system-level issues. Frameworks: astropy, Django, xarray. |
| Agentless + Claude 3.5 (3) | Order-sensitive configuration bugs, parsing bugs, implicit assumption violations. Frameworks: Django, pylint. |

---

<a id="combined-strengths"></a>
## Combined: Claude 3.5 Agents + GPT-4o MASAI

### Easy Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| OpenHands + Claude 3.5 (8) | Code generation, serialization, framework-specific edge cases. Frameworks: Django, Sphinx, sympy, requests. |
| Agentless + Claude 3.5 (5) | Attribute access bugs, state management, data flow. Frameworks: Django, matplotlib, scikit-learn. |
| AutoCodeRover + Claude 3.5 (3) | Boundary conditions, mathematical edge cases. Frameworks: Django, sympy, Sphinx. |
| SWE-agent + Claude 3.5 (1) | API inconsistencies. Frameworks: Django. |
| MASAI + GPT-4o (0) | — |

### Moderate Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| OpenHands + Claude 3.5 (15) | Mathematical/symbolic computation, edge cases, query construction. Frameworks: Django, sympy, astropy, matplotlib. |
| Agentless + Claude 3.5 (14) | Configuration/API integration, parameter handling, type consistency. Frameworks: Django, astropy, Sphinx, xarray, matplotlib. |
| AutoCodeRover + Claude 3.5 (9) | Data structure edge cases, API boundaries, inheritance bugs. Frameworks: Django, astropy, xarray, sympy. |
| SWE-agent + Claude 3.5 (4) | API behavioral inconsistencies, data preservation. Frameworks: Django, matplotlib, xarray. |
| MASAI + GPT-4o (4) | RFC/specification compliance, boundary conditions, zero-dimension edge cases. Frameworks: Django, sympy, scikit-learn. |

### Hard Tier

| Agent | Bug Types and Frameworks |
|-------|--------------------------|
| OpenHands + Claude 3.5 (4) | API consistency, data format parsing, system-level issues. Frameworks: astropy, Django, xarray. |
| Agentless + Claude 3.5 (3) | Order-dependent configuration, implicit assumptions. Frameworks: Django, pylint. |
| AutoCodeRover + Claude 3.5 (0) | — |
| SWE-agent + Claude 3.5 (0) | — |
| MASAI + GPT-4o (0) | — |
