import collections
import string
class MonsterDiagnosisAgent:
    def __init__(self):
        # If you want to do any initial processing, add it here.
        pass

    def _get_combined_symptoms(self, diseases_to_check, all_diseases):
        """
        Calculates the combined symptoms for a given set of diseases based on the rules.
        """
        # Vitamins are A-Z
        vitamins = list(string.ascii_uppercase)
        
        combined_symptoms = {}
        for vit in vitamins:
            # Count the effects of the selected diseases on this vitamin
            plus_count = 0
            minus_count = 0
            
            for disease_name in diseases_to_check:
                # Safely access the symptom, defaulting to '0' if the disease dictionary is incomplete 
                # (though problem implies full 'A'-'Z' keys)
                symptom = all_diseases[disease_name].get(vit, "0")
                if symptom == "+":
                    plus_count += 1
                elif symptom == "-":
                    minus_count += 1
            
            # Determine the combined effect: move in the direction of the largest count
            if plus_count > minus_count:
                combined_symptoms[vit] = "+"
            elif minus_count > plus_count:
                combined_symptoms[vit] = "-"
            else:
                combined_symptoms[vit] = "0"
                
        return combined_symptoms

    def _check_match(self, combined_symptoms, patient_symptoms):
        """
        Checks if the combined symptoms exactly match the patient's symptoms for all vitamins.
        """
        # Since both dictionaries are expected to contain all A-Z vitamins, we can compare directly.
        for vit, patient_symp in patient_symptoms.items():
            combined_symp = combined_symptoms.get(vit)
            
            if combined_symp != patient_symp:
                return False
        return True

    def solve(self, diseases, patient):
        # All available disease names, sorted to ensure consistent set generation order.
        all_disease_names = sorted(diseases.keys())
        num_diseases = len(all_disease_names)
        
        # BFS Queue: stores (current_disease_set_names, index_of_last_disease_added)
        # The index prevents permutations and redundant subsets (e.g., we only generate [A, B], not [B, A]).
        # The initial state is an empty set (size 0) with a virtual index of -1.
        queue = collections.deque([([], -1)])
        
        # Use a set to keep track of visited disease subsets (as tuples) to avoid cycles/redundancy.
        visited = {tuple()} 
        
        # Special case: Check if the patient is completely normal (all '0'). 
        # An empty set of diseases is the smallest explanation for a normal patient.
        if all(symptom == "0" for symptom in patient.values()):
            return []

        while queue:
            current_set_list, last_index = queue.popleft()
            current_set = tuple(current_set_list)

            # Generate Next Level Sets
            # Try adding one new disease to the current set. Start from `last_index + 1`
            # to only generate new combinations (avoid duplicates).
            for next_index in range(last_index + 1, num_diseases):
                new_disease = all_disease_names[next_index]
                
                # Create the new disease set (list, then tuple for hashing)
                new_set_list = current_set_list + [new_disease]
                new_set_tuple = tuple(new_set_list)
                
                if new_set_tuple not in visited:
                    visited.add(new_set_tuple)
                    
                    # --- Check Match for the NEW Set ---
                    combined = self._get_combined_symptoms(new_set_list, diseases)
                    
                    if self._check_match(combined, patient):
                        # BFS guarantees the first match we find is the smallest.
                        return new_set_list 
                    
                    # If it's not a match, add it to the queue to explore subsets of size + 1
                    queue.append((new_set_list, next_index))
                    
        # If the queue is empty and no solution was found, 
        # we return an empty list (though the problem assumes a solution exists).
        return []
