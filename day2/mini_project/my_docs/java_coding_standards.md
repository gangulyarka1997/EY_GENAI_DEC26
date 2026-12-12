# Java Coding Standards (Meridian Engineering)

## Logging
Use SLF4J with parameterised messages, for example log.info("Payment {} sent", id). Never log PII: no account numbers, card numbers, PAN, Aadhaar or OTP values. Mask account numbers to the last 4 digits. Log level in production is INFO; DEBUG needs a change request.

## Exceptions
Never catch Exception or Throwable without re-throwing. Wrap checked exceptions in a domain exception such as PaymentFailedException. Every REST controller uses the shared @ControllerAdvice so errors return the standard error JSON with an errorCode.

## Naming and size
Classes are nouns in PascalCase, methods are verbs in camelCase. A method should be under 40 lines and a class under 400 lines. Constants are UPPER_SNAKE_CASE.

## Tests
New code needs at least 80% line coverage in the changed files. Use JUnit 5 and Mockito. Integration tests use Testcontainers, never a shared database.
