# One sentence through GPT-2

GPT-2 is a program that OpenAI published in 2019. You give it some text, and it guesses what comes next. The
chatbots that came later are built on the same idea. This page gives it one sentence:

> When Mary and John went to the store, John gave a drink to

It answers "Mary". Below is what happens in between, with the real numbers from one run. You don't need to
know any programming.

## 1. The sentence is cut into pieces

![The sentence in 14 boxes, one for each word and one for the comma, with a number under each. Mary is number 5335, and both Johns are 1757. A line leads from Mary to 64 small colored squares, the first of her 768 numbers.](one-sentence-pieces.svg)

GPT-2 has a list of 50,257 pieces of text, and everything it reads is made of those. In this sentence each piece is a
whole word or the comma. A rare word would be cut into several. From here on, GPT-2 works with
numbers and never sees a letter.

Each piece becomes 768 numbers. They come from a big table, and nobody chose what's in it. The table
started out random and was adjusted a little at a time while GPT-2 practiced on millions of web pages. Both Johns
start with the same 768 numbers, and a second table adds where in the sentence each one stands.

## 2. The pieces look at each other

Twelve times over, each piece looks at itself and the pieces before it, takes something from them, and changes its
own numbers. These twelve rounds are called layers. In each layer 12 "heads" look at the same time, each in its own
way, so there are 144.

The guess comes from the last piece, "to". So where does it look?

![How three heads divide their look over the 14 pieces. Layer 11's head 8 gives Mary 58%, and without that head her chance goes up from 45% to 68%. Layer 12's head 11 gives her 53%, and without it her chance goes up to 73%. Layer 11's head 1 gives her 32%, and without it her chance goes down to 32%.](one-sentence-looks.svg)

The first two rows are the heads that look at Mary the most. It would be easy to say that they're why GPT-2 answers
"Mary". To find out, I switched off each of the 144 heads, one at a time, and asked again.

Without either of those two, Mary's chance goes **up**. They work against the name that they look at. The third head looks
at her less, and without it her chance goes down. So where a head looks doesn't tell you what it
does there.

I'm not the first to see this. The sentence comes from [a paper by five researchers](https://arxiv.org/abs/2211.00593),
who took apart in 2022 how GPT-2 handles sentences like it. They found that the first two heads push against names
and the third one copies them. They suspect that the first two keep GPT-2 from being too sure.

## 3. The guess takes shape

You can stop after any layer and ask for the best guess so far.

![The best guess after each layer. With no layer it's destro, and then get, get, be, fill, drink, drink, accompany, the, them and them. After layers 11 and 12 it's Mary, with 61% and then 45%. Mary's place in the list goes from 43,494 to 24 after layer 9, 2 after layer 10, and 1 after layer 11.](one-sentence-layers.svg)

The first guesses make no sense: "destro" is the start of "destroy". After layer 9 it's "them", which would
fit. Mary comes first after layer 11. The last layer makes GPT-2 less sure of her, and one
of the two heads that work against her is in that layer.

GPT-2 was only ever trained to answer after layer 12, so take the early guesses as a rough look inside.

## 4. The answer is a list of chances

GPT-2 doesn't pick a word. It gives each of the 50,257 pieces a chance, and all of them together make 100%.

![Two lists of the five likeliest answers. After John gave a drink to: Mary 45%, them 21%, the 7%, John 6%, her 4%. After Mary gave a drink to: John 30%, them 24%, the 13%, Mary 5%, her 3%.](one-sentence-next.svg)

On the right is a check. Change one word, so that Mary gives the drink, and the answer changes to John. So GPT-2 isn't
just picking the first name or the more common one.

To write more, you add a piece to the sentence and ask again. If you take the likeliest one each time, this
sentence goes on: *Mary and said, "Mary, I have a drink for*.

## What this doesn't show

- **It's one sentence**, and one that's known to work. With another, GPT-2 may do something else.
- **It's the smallest GPT-2**, with 124 million numbers. Today's models are far bigger, and these heads are its own.
- **It doesn't say that GPT-2 understands** who has the drink. It shows what the program works out.
- **Switching a head off is rough.** The layers after it never met a GPT-2 without that head, so part of the change can come
  from that.

## Where the numbers come from

`python docs/follow_sentence.py run` loads the real GPT-2 and writes [one-sentence.json](one-sentence.json), and
`python docs/follow_sentence.py` draws the pictures from it. It ran [on GitHub](https://github.com/devfrankduah/glassbox/actions/runs/52687170026)
on 30 December 2026. [docs/gpt2.md](gpt2.md) shows that glassbox's GPT-2 gives the same numbers as the usual
version of it.
