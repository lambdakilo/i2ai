import os
from math import log, exp
from typing import Sequence

SMALL_NUMBER = 0.00001


def get_occurrences(filename: str) -> dict[str, int]:
    results: dict[str, int] = {}
    dir_path = os.path.dirname(os.path.realpath(__file__))

    try:
        with open(os.path.join(dir_path, '..', filename)) as file:
            for line in file:
                count, word = line.strip().split(' ')
                results[word] = int(count)

        return results

    except FileNotFoundError:
        print("File %s was not found." % filename)
        raise
    except Exception as e:
        print("Something terrible happened: %s" % str(e))
        raise


def get_words(filename: str):
    dir_path = os.path.dirname(os.path.realpath(__file__))

    try:
        with open(os.path.join(dir_path, '..', filename)) as file:
            words = [word for line in file for word in line.split()]

        return words

    except FileNotFoundError:
        print("File %s was not found." % filename)
        raise
    except Exception as e:
        print("Something terrible happened: %s", str(e))
        raise


class SpamHam:
    """ Naive Bayes spam filter
        :attr spam: dictionary of occurrences for spam messages {word: count}
        :attr ham: dictionary of occurrences for ham messages {word: count}
    """

    def __init__(self, spam_file: str, ham_file: str):
        self.spam: dict[str, int] = get_occurrences(spam_file)
        self.ham: dict[str, int] = get_occurrences(ham_file)

    def evaluate_from_file(self, filename: str):
        words = get_words(filename)
        return self.evaluate(words)

    def evaluate_from_input(self):
        words = input().split()
        return self.evaluate(words)

    def evaluate(self, words: Sequence[str]):
        """
        :param words: Array of str
        :return: probability that the message is spam (float)
        """
        # Implement me
        conditional_probabilities: dict[str, tuple[float, float]] = {}
        for word in words:
            spam_probability = self.spam[word] / 75268 if word in self.spam else SMALL_NUMBER
            ham_probability = self.ham[word] / 290673 if word in self.ham else SMALL_NUMBER
            conditional_probabilities[word] = (spam_probability, ham_probability)
        
        logR = log(0.5) - log(0.5)
        for word in words:
            logR = logR + log(conditional_probabilities[word][0]) - log(conditional_probabilities[word][1])
        return exp(logR) / (1 + exp(logR))