package dev.encore.service;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication
@EnableScheduling
public class EncoreApplication {

    public static void main(String[] args) {
        SpringApplication.run(EncoreApplication.class, args);
    }
}
