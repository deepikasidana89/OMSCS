# MonsterClassificationAgent.py

from collections import defaultdict
import math

class MonsterClassificationAgent:
    """
    Naive Bayes classifier over discrete attributes with Laplace smoothing.
    Assumptions match the project spec:
      - Attributes are independent.
      - Known finite domains.
      - Parameters listed are all that matter.
    """

    # Known domains for Laplace smoothing (|domain| used as denominator offset)
    DOMAINS = {
        "size": ["tiny", "small", "medium", "large", "huge"],
        "color": ["black", "white", "brown", "gray", "red", "yellow", "blue", "green", "orange", "purple"],
        "covering": ["fur", "feathers", "scales", "skin"],
        "foot-type": ["paw", "hoof", "talon", "foot", "none"],
        "leg-count": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "arm-count": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "eye-count": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "horn-count": [0, 1, 2],
        "lays-eggs": [True, False],
        "has-wings": [True, False],
        "has-gills": [True, False],
        "has-tail": [True, False],
    }

    def solve(self, labeled_samples, unlabeled_monster):
        """
        labeled_samples: list of (monster_dict, is_species_bool)
        unlabeled_monster: monster_dict
        Return: True if predicted positive species, else False
        """

        if not labeled_samples:
            # No data: with symmetry, default to False conservatively
            return False

        # Count priors
        class_counts = {True: 0, False: 0}
        # Conditional counts: counts[attr][value][class] -> int
        counts = {attr: defaultdict(lambda: {True: 0, False: 0})
                  for attr in self.DOMAINS.keys()}

        # Tally counts
        for monster, is_pos in labeled_samples:
            class_counts[is_pos] += 1
            for attr, domain in self.DOMAINS.items():
                v = monster[attr]
                counts[attr][v][is_pos] += 1

        total = class_counts[True] + class_counts[False]
        # If for some reason all labels are one class, still handle smoothly
        prior_pos = class_counts[True] / total if total > 0 else 0.5
        prior_neg = class_counts[False] / total if total > 0 else 0.5

        # Compute log-posteriors with Laplace smoothing:
        # P(attr=value | class) = (count + 1) / (class_count + |domain|)
        logp_pos = math.log(prior_pos + 1e-12)
        logp_neg = math.log(prior_neg + 1e-12)

        for attr, domain in self.DOMAINS.items():
            v = unlabeled_monster[attr]
            dom_size = len(domain)

            # Positive class likelihood
            cnt_pos = counts[attr][v][True]
            denom_pos = class_counts[True] + dom_size
            logp_pos += math.log((cnt_pos + 1) / denom_pos)

            # Negative class likelihood
            cnt_neg = counts[attr][v][False]
            denom_neg = class_counts[False] + dom_size
            logp_neg += math.log((cnt_neg + 1) / denom_neg)

        # Decide by higher log-posterior
        return logp_pos >= logp_neg
