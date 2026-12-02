<think>
Okay, I need to write a single Python file that contains a tokenizer, recursive-descent parser, and evaluator that supports +, -, *, /, ^, parentheses, and variables. It should work as a REPL. Let me think about how to approach this.

First, the tokenizer. The tokens would be numbers, operators, parentheses, and variables. So I need to parse the input into these tokens. Maybe using a simple tokenizer that splits the input into these components. For example, numbers can be split by whitespace, operators by spaces, and parentheses by matching the opening and closing brackets.

Next, the parser. This is a recursive descent parser. I need to define the different tokens and their corresponding parse trees. For example, numbers and variables are simple tokens, and operators have their own parse trees. Parentheses would require matching the opening and closing brackets. Variables would be tokens that can be used in the parser.

Then, the evaluator. This would process the parse trees and evaluate the expressions. I need to handle the different operators and their precedence. Also, variables need to be evaluated in the correct order.

Wait, but how to structure the parser? Maybe using a class-based approach. Let's think about the tokens. Let's define a Token class with types like Number, Operator, Parentheses, Variable. Then, the parser would parse these tokens and build the parse tree.

For the recursive descent parser, I need to define the parse functions for each token. For example, the number parser would return a number, the variable parser would return a variable, the operator parser would return an operator, and the parentheses parser would return a parse tree.

The evaluator would then process these parse trees. For example, if the parse tree is a number, it would return the value. If it's an operator, it would apply the operator to the operands. Parentheses would need to be handled first.

Now, how