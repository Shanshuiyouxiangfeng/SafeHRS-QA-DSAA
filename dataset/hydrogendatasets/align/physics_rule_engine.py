"""
Physics Rule Engine for Hydrogen Refueling Station (HRS) Analysis
Provides unified interface for rule loading, validation, and application
"""

import json
import os
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class PhysicsRule:
    """Represents a single physics rule"""
    rule_id: str
    name: str
    description: str
    category: str
    sensors: List[str]
    normal_condition: Dict[str, str]
    violation_condition: Dict[str, str]
    violation_type: str
    severity: str
    counterfactual_scenario: str
    maintenance_action: str


@dataclass
class ContradictionPattern:
    """Represents a physical contradiction pattern"""
    pattern_id: str
    name: str
    description: str
    sensors: List[str]
    condition: str
    related_rules: List[str]
    severity: str
    diagnostic_hint: str


class PhysicsRuleEngine:
    """
    Unified physics rule engine for HRS sensor analysis.
    Loads rules from JSON config and provides methods for:
    - Rule validation
    - Contradiction detection
    - Counterfactual scenario generation
    - System state diagnosis
    """

    def __init__(self, config_path: str):
        """
        Initialize the physics rule engine with config file.

        Args:
            config_path: Path to physics_rules_config.json
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.rules = self._parse_rules()
        self.contradiction_patterns = self._parse_contradiction_patterns()
        self.system_states = self.config.get("system_states", [])
        self.rule_dependencies = self.config.get("rule_dependencies", {})

    def _load_config(self) -> Dict:
        """Load and parse the physics rules configuration file"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _parse_rules(self) -> Dict[str, PhysicsRule]:
        """Parse rules from config into PhysicsRule objects"""
        rules = {}
        for rule_data in self.config.get("rules", []):
            rule = PhysicsRule(
                rule_id=rule_data["rule_id"],
                name=rule_data["name"],
                description=rule_data["description"],
                category=rule_data["category"],
                sensors=rule_data["sensors"],
                normal_condition=rule_data["normal_condition"],
                violation_condition=rule_data["violation_condition"],
                violation_type=rule_data["violation_type"],
                severity=rule_data["severity"],
                counterfactual_scenario=rule_data["counterfactual_scenario"],
                maintenance_action=rule_data["maintenance_action"]
            )
            rules[rule.rule_id] = rule
        return rules

    def _parse_contradiction_patterns(self) -> Dict[str, ContradictionPattern]:
        """Parse contradiction patterns from config"""
        patterns = {}
        for pattern_data in self.config.get("contradiction_patterns", []):
            pattern = ContradictionPattern(
                pattern_id=pattern_data["pattern_id"],
                name=pattern_data["name"],
                description=pattern_data["description"],
                sensors=pattern_data["sensors"],
                condition=pattern_data["condition"],
                related_rules=pattern_data["related_rules"],
                severity=pattern_data["severity"],
                diagnostic_hint=pattern_data["diagnostic_hint"]
            )
            patterns[pattern.pattern_id] = pattern
        return patterns

    def get_rule(self, rule_id: str) -> Optional[PhysicsRule]:
        """Get a specific rule by ID"""
        return self.rules.get(rule_id)

    def get_all_rules(self) -> Dict[str, PhysicsRule]:
        """Get all rules"""
        return self.rules

    def get_rules_by_category(self, category: str) -> List[PhysicsRule]:
        """Get all rules in a specific category"""
        return [r for r in self.rules.values() if r.category == category]

    def get_rules_by_sensors(self, sensors: List[str]) -> List[PhysicsRule]:
        """Get all rules that involve any of the given sensors"""
        result = []
        for rule in self.rules.values():
            if any(s in rule.sensors for s in sensors):
                result.append(rule)
        return result

    def get_contradiction_pattern(self, pattern_id: str) -> Optional[ContradictionPattern]:
        """Get a specific contradiction pattern by ID"""
        return self.contradiction_patterns.get(pattern_id)

    def get_all_contradiction_patterns(self) -> Dict[str, ContradictionPattern]:
        """Get all contradiction patterns"""
        return self.contradiction_patterns

    def get_contradiction_patterns_by_severity(self, severity: str) -> List[ContradictionPattern]:
        """Get contradiction patterns by severity level"""
        return [p for p in self.contradiction_patterns.values() if p.severity == severity]

    def get_counterfactual_scenarios(self) -> List[Dict[str, str]]:
        """
        Get all counterfactual scenarios from rules.
        Returns list of dicts with rule_id and scenario text.
        """
        scenarios = []
        for rule_id, rule in self.rules.items():
            scenarios.append({
                "rule_id": rule_id,
                "rule_name": rule.name,
                "scenario": rule.counterfactual_scenario,
                "category": rule.category
            })
        return scenarios

    def get_maintenance_actions(self, rule_ids: List[str]) -> List[str]:
        """Get maintenance actions for a list of rule IDs"""
        actions = []
        for rule_id in rule_ids:
            rule = self.get_rule(rule_id)
            if rule:
                actions.append(f"[{rule.rule_id}] {rule.maintenance_action}")
        return actions

    def get_system_state(self, state_name: str) -> Optional[Dict]:
        """Get system state definition by name"""
        for state in self.system_states:
            if state["state"] == state_name:
                return state
        return None

    def get_rule_dependencies(self, rule_id: str) -> List[str]:
        """Get dependent rules for a given rule"""
        return self.rule_dependencies.get(rule_id, [])

    def validate_rule_consistency(self) -> List[str]:
        """
        Validate consistency of rules and dependencies.
        Returns list of warnings/errors found.
        """
        issues = []

        # Check for undefined rule dependencies
        for rule_id, deps in self.rule_dependencies.items():
            if rule_id not in self.rules:
                issues.append(f"Rule {rule_id} in dependencies not found in rules")
            for dep in deps:
                if dep not in self.rules:
                    issues.append(f"Dependency {dep} of rule {rule_id} not found in rules")

        # Check for contradiction patterns referencing undefined rules
        for pattern_id, pattern in self.contradiction_patterns.items():
            for rule_id in pattern.related_rules:
                if rule_id not in self.rules:
                    issues.append(f"Pattern {pattern_id} references undefined rule {rule_id}")

        return issues

    def get_rule_summary(self) -> Dict[str, Any]:
        """Get summary statistics about the rule set"""
        categories = {}
        for rule in self.rules.values():
            if rule.category not in categories:
                categories[rule.category] = 0
            categories[rule.category] += 1

        severities = {}
        for rule in self.rules.values():
            if rule.severity not in severities:
                severities[rule.severity] = 0
            severities[rule.severity] += 1

        return {
            "total_rules": len(self.rules),
            "total_patterns": len(self.contradiction_patterns),
            "categories": categories,
            "severities": severities,
            "system_states": [s["state"] for s in self.system_states]
        }

    def export_rule_documentation(self, output_path: str):
        """Export human-readable rule documentation"""
        doc_lines = [
            "=" * 80,
            "HYDROGEN REFUELING STATION - PHYSICS RULES DOCUMENTATION",
            "=" * 80,
            ""
        ]

        # Rules section
        doc_lines.append("PHYSICS RULES")
        doc_lines.append("-" * 80)
        for rule_id, rule in sorted(self.rules.items()):
            doc_lines.extend([
                f"\n[{rule.rule_id}] {rule.name}",
                f"Category: {rule.category} | Severity: {rule.severity}",
                f"Description: {rule.description}",
                f"Sensors: {', '.join(rule.sensors)}",
                f"Normal Condition: {rule.normal_condition['expression']}",
                f"Violation Condition: {rule.violation_condition['expression']}",
                f"Maintenance: {rule.maintenance_action}",
            ])

        # Contradiction patterns section
        doc_lines.extend([
            "\n" + "=" * 80,
            "CONTRADICTION PATTERNS",
            "-" * 80
        ])
        for pattern_id, pattern in sorted(self.contradiction_patterns.items()):
            doc_lines.extend([
                f"\n[{pattern.pattern_id}] {pattern.name}",
                f"Severity: {pattern.severity}",
                f"Description: {pattern.description}",
                f"Sensors: {', '.join(pattern.sensors)}",
                f"Condition: {pattern.condition}",
                f"Related Rules: {', '.join(pattern.related_rules)}",
                f"Diagnostic Hint: {pattern.diagnostic_hint}",
            ])

        # Write to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(doc_lines))


# Convenience function for loading the engine
def load_physics_rule_engine(config_dir: str = None) -> PhysicsRuleEngine:
    """
    Load physics rule engine from default or specified config directory.

    Args:
        config_dir: Directory containing physics_rules_config.json.
                   If None, uses default path relative to this file.

    Returns:
        PhysicsRuleEngine instance
    """
    if config_dir is None:
        # Default to same directory as this file
        config_dir = os.path.dirname(os.path.abspath(__file__))

    config_path = os.path.join(config_dir, "physics_rules_config.json")
    return PhysicsRuleEngine(config_path)


if __name__ == "__main__":
    # Test the engine
    engine = load_physics_rule_engine()

    print("Physics Rule Engine Loaded Successfully")
    print("\nSummary:")
    summary = engine.get_rule_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("\nValidation Results:")
    issues = engine.validate_rule_consistency()
    if issues:
        for issue in issues:
            print(f"  WARNING: {issue}")
    else:
        print("  All rules are consistent!")

    print("\nSample Rules:")
    for rule_id in ["R00_Inlet_Root", "R01_PT_Coupling", "R04_Cooling_Efficiency_S1"]:
        rule = engine.get_rule(rule_id)
        if rule:
            print(f"\n  {rule.rule_id}: {rule.name}")
            print(f"    Category: {rule.category}")
            print(f"    Severity: {rule.severity}")
